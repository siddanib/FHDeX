#include "myfunc.H"
#include <CellFlowChart.H>
#include <AMReX.H>
#include "mykernel.H"
#include <AMReX_BCRec.H>
#include <AMReX_BCUtil.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_Math.H>
#include <AMReX_Random.H>
#include "common_functions.H"
#include "rng_functions.H"
#include <limits>
#include <torch/script.h>
#include <type_traits>

namespace {

using namespace amrex;

constexpr torch::Dtype TorchRealDType ()
{
    if constexpr (std::is_same_v<amrex::Real, float>) {
        return torch::kFloat32;
    } else {
        return torch::kFloat64;
    }
}

struct ScopedDisableFPExcept
{
    explicit ScopedDisableFPExcept (amrex::FPExcept excepts)
        : m_prev(amrex::disableFPExcept(excepts))
    {}

    ~ScopedDisableFPExcept ()
    {
        amrex::setFPExcept(m_prev);
    }

    ScopedDisableFPExcept (ScopedDisableFPExcept const&) = delete;
    ScopedDisableFPExcept& operator= (ScopedDisableFPExcept const&) = delete;

private:
    amrex::FPExcept m_prev;
};

// This function updates the flux history as the scaling is very different
// flux history is in NET PARTICLES CROSSING and NOT NUMBER DENSITY
// Do NOT update hist_count in this function
void UpdateMLFluxHistory (int hist_count, int history_len,
                          amrex::Geometry const& geom,
                          amrex::MultiFab const& flux_new,
                          amrex::MultiFab& flux_hist)
{
    if (history_len == 0) { return;}

    if (hist_count < history_len) {
        const int head = hist_count;
        amrex::MultiFab::Copy(flux_hist, flux_new, 0, head, 1, 0);
        // Keep shared faces consistent across ranks for ML history.
        flux_hist.OverrideSync(geom.periodicity());
    }
    else {
        if (history_len == 1) {
            amrex::MultiFab::Copy(flux_hist, flux_new, 0, 0, 1, 0);
        } else {
            // History full: shift left by 1 to keep most recent hist_len entries.
            amrex::MultiFab flux_hist_copy(flux_hist.boxArray(),
                                           flux_hist.DistributionMap(),
                                           flux_hist.nComp()-1, 0);
            amrex::MultiFab::Copy(flux_hist_copy, flux_hist, 1, 0,
                                  flux_hist.nComp()-1, 0);
            amrex::MultiFab::Swap(flux_hist, flux_hist_copy, 0, 0,
                                  flux_hist.nComp()-1, 0);
            const int head = history_len - 1;
            amrex::MultiFab::Copy(flux_hist, flux_new, 0, head, 1, 0);
        }
        flux_hist.OverrideSync(geom.periodicity());
    }
}

void FillMLStochFluxDir (int dir,
                         const amrex::Real dvol,
                         amrex::MultiFab& stochFlux_dir,
                         amrex::MultiFab const& phi_old,
                         amrex::MultiFab const* phi_hist,
                         amrex::MultiFab* flux_hist,
                         amrex::Geometry const& geom,
                         int hist_count, int history_len,
                         int flow_steps, amrex::Real flow_t0, amrex::Real flow_t1,
                         torch::jit::script::Module* module,
                         bool use_cuda, amrex::Real ml_input_scale,
                         amrex::Real ml_output_mn_fctr,
                         amrex::Real ml_output_std_fctr,
                         bool quantize_ml_output,
                         bool external_potential_enabled)
{
    if (module == nullptr) {
        amrex::Abort("ML flux mode requires a loaded TorchScript model.");
    }
    if (history_len > 0 && phi_hist == nullptr) {
        amrex::Abort("ML flux mode requires phi history buffers when history_len > 0.");
    }
    if (history_len > 0 && flux_hist == nullptr) {
        amrex::Abort("ML flux mode requires flux history buffers when history_len > 0.");
    }

    const int dens_T = hist_count + 1;
    const int flux_T = (hist_count == 0) ? 1 : hist_count;
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(phi_old,TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        bool quntz_l = quantize_ml_output;
        const Box& fbx = mfi.nodaltilebox(dir);
        const auto lo = amrex::lbound(fbx);
        const auto nbox = fbx.size();

        int ncell = AMREX_D_TERM(nbox[0], * nbox[1], * nbox[2]);

        amrex::Gpu::ManagedVector<amrex::Real> dens_buf(ncell * dens_T * 2);
        amrex::Gpu::ManagedVector<amrex::Real> flux_buf(ncell * flux_T);
        amrex::Gpu::ManagedVector<amrex::Real> x_buf(ncell);
        auto const& phi = phi_old.array(mfi);
        auto const& stoch = stochFlux_dir.array(mfi);
        auto const phi_hist_arr = (phi_hist != nullptr)
            ? phi_hist->const_array(mfi)
            : amrex::Array4<amrex::Real const>{};
        auto const flux_hist_arr = (flux_hist != nullptr)
            ? flux_hist->const_array(mfi)
            : amrex::Array4<amrex::Real const>{};

        auto dens_ptr = dens_buf.dataPtr();
        auto flux_ptr = flux_buf.dataPtr();
        auto x_ptr = x_buf.dataPtr();

        amrex::ParallelFor(fbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            int ii = i - lo.x;
            int jj = j - lo.y;
            int index = jj*nbox[0] + ii;
#if AMREX_SPACEDIM == 3
            int kk = k - lo.z;
            index += kk*nbox[0]*nbox[1];
#endif
            int iL = i;
            int jL = j;
            int kL = k;
            int iR = i;
            int jR = j;
            int kR = k;

            if (dir == 0) {
                iL = i - 1;
                iR = i;
            } else if (dir == 1) {
                jL = j - 1;
                jR = j;
            } else {
                kL = k - 1;
                kR = k;
            }

            // ML model inputs are in terms of Number of particles
            // followed by scaling
            amrex::Real phiL = phi(iL, jL, kL, 0);
            phiL *= (dvol/ml_input_scale);
            amrex::Real phiR = phi(iR, jR, kR, 0);
            phiR *= (dvol/ml_input_scale);

            int dens_base = index * dens_T * 2;
            for (int h = 0; h < hist_count; ++h) {
                int comp = h;
                amrex::Real phiLh = phi_hist_arr(iL, jL, kL, comp);
            	phiLh *= (dvol/ml_input_scale);
                amrex::Real phiRh = phi_hist_arr(iR, jR, kR, comp);
                phiRh *= (dvol/ml_input_scale);
                int off = dens_base + h * 2;
                dens_ptr[off + 0] = std::max(phiLh, amrex::Real(0.));
                dens_ptr[off + 1] = std::max(phiRh, amrex::Real(0.));
            }
            int cur_off = dens_base + hist_count * 2;
            dens_ptr[cur_off + 0] = std::max(phiL, amrex::Real(0.));
            dens_ptr[cur_off + 1] = std::max(phiR, amrex::Real(0.));

            // For flux it is net particles crossing
            if (hist_count == 0) {
                flux_ptr[index] = 0.0;
            } else {
                int flux_base = index * flux_T;
                for (int h = 0; h < hist_count; ++h) {
                    int comp = h;
                    flux_ptr[flux_base + h] = flux_hist_arr(i, j, k, comp);
                    flux_ptr[flux_base + h] /= ml_input_scale;
                }
            }

            x_ptr[index] = stoch(i,j,k,0);
        });

        amrex::Gpu::synchronize();

        auto opts = torch::TensorOptions().dtype(TorchRealDType());
#ifdef AMREX_USE_CUDA
        if (use_cuda) {
            opts = opts.device(torch::Device(torch::kCUDA, amrex::Gpu::Device::deviceId()));
        } else {
            opts = opts.device(torch::kCPU);
        }
#else
        amrex::ignore_unused(use_cuda);
        opts = opts.device(torch::kCPU);
#endif
        at::Tensor dens_t     = torch::from_blob(dens_buf.dataPtr(), {ncell, dens_T, 2}, opts).clone();
        at::Tensor flux_t     = torch::from_blob(flux_buf.dataPtr(), {ncell, flux_T, 1}, opts).clone();
        at::Tensor tgt_t     = torch::from_blob(x_buf.dataPtr(),    {ncell, 1, 1},    opts).clone();

        torch::InferenceMode guard;
        const int steps = (flow_steps > 0) ? flow_steps : 1;
        amrex::Real dt = (flow_t1 - flow_t0) / static_cast<amrex::Real>(steps);
        for (int s = 0; s < steps; ++s) {
            amrex::Real tval = flow_t0 + dt * static_cast<amrex::Real>(s);
            at::Tensor time_pst = torch::full({ncell, 1, 1}, tval, opts);
            at::Tensor grad_t;
#ifdef AMREX_USE_CUDA
            grad_t = module->forward({tgt_t, dens_t, flux_t, time_pst}).toTensor();
#else
#ifdef AMREX_USE_OMP
#pragma omp critical(torch_jit_forward_cpu)
#endif
            {
                ScopedDisableFPExcept no_fpe(amrex::FPExcept::all);
                grad_t = module->forward({tgt_t, dens_t, flux_t, time_pst}).toTensor();
            }
#endif
            if (grad_t.dim() == 1) {
                grad_t = grad_t.view({ncell, 1, 1});
            } else if (grad_t.dim() == 2) {
                grad_t = grad_t.view({ncell, 1, grad_t.size(1)});
            }
            if (grad_t.dim() != 3 || grad_t.size(1) != 1 || grad_t.size(2) != 1) {
                amrex::Abort("ML flow model must return shape (ncell,1,1) or compatible.");
            }
            grad_t = torch::nan_to_num(grad_t, 0.0, 0.0, 0.0);
            tgt_t = torch::nan_to_num(tgt_t + dt * grad_t, 0.0, 0.0, 0.0);
        }
        tgt_t = tgt_t.contiguous();
        //amrex::Gpu::ManagedVector<amrex::Real> out_buf(ncell);
        //auto acc = tgt_t.accessor<amrex::Real,3>();
        //for (int n = 0; n < ncell; ++n) {
        //    out_buf[n] = acc[n][0][0];
        //}

        //auto out_ptr = out_buf.dataPtr();
        auto out_ptr = tgt_t.data_ptr<amrex::Real>();
        amrex::ParallelForRNG(fbx, [=] AMREX_GPU_DEVICE (int i, int j, int k,
                                           amrex::RandomEngine const& engine)
        {
            int ii = i - lo.x;
            int jj = j - lo.y;
            int index = jj*nbox[0] + ii;
#if AMREX_SPACEDIM == 3
            int kk = k - lo.z;
            index += kk*nbox[0]*nbox[1];
#endif
            int iL = i;
            int jL = j;
            int kL = k;
            int iR = i;
            int jR = j;
            int kR = k;

            if (dir == 0) {
                iL = i - 1;
                iR = i;
            } else if (dir == 1) {
                jL = j - 1;
                jR = j;
            } else {
                kL = k - 1;
                kR = k;
            }
            amrex::Real flux_val = out_ptr[index];
            // The output is scaled net particles crossing
            amrex::Real phiL = phi(iL, jL, kL, 0);
            phiL *= dvol;
            phiL = std::max(phiL, amrex::Real(0.));
            amrex::Real phiR = phi(iR, jR, kR, 0);
            phiR *= dvol;
            phiR = std::max(phiR, amrex::Real(0.));
            if (flux_val != flux_val ||
                flux_val > std::numeric_limits<amrex::Real>::max() ||
                flux_val < -std::numeric_limits<amrex::Real>::max()) {
                flux_val = amrex::Real(0.0);
            }
            flux_val *= ml_output_std_fctr * std::sqrt(std::max(phiL + phiR, amrex::Real(0.0)));
            flux_val += ml_output_mn_fctr*(phiL-phiR);
            // When external potential is active, defer quantization to
            // compute_flux_{x,y}_quantized where it is applied to the combined
            // ML + external potential flux. The limiter is always applied here
            // to guard against unreasonable ML model outputs regardless.
            if (quntz_l && !external_potential_enabled) {
                phiL = std::floor(phiL);
                phiR = std::floor(phiR);
                amrex::Real rand_val = amrex::Random(engine);
                if (rand_val > flux_val-std::floor(flux_val)) {
                    flux_val =  std::floor(flux_val);
                }
                else {
                    flux_val = std::ceil(flux_val);
                }
            }
            // Limiter in ML convention (L→R positive): cap by the source
            // cell's particle count to prevent the ML flux alone from
            // draining a cell below zero.
            flux_val = std::min(flux_val, phiL);
            flux_val = std::max(flux_val, -phiR);
            stoch(i,j,k,0) = flux_val;
        });
    }
    // The new fluxes are in terms of Net particles crossing
    // Save them to flux_hist
    if (flux_hist != nullptr) {
        UpdateMLFluxHistory(hist_count, history_len,
                            geom, stochFlux_dir, *flux_hist);
    }
}

// flux_mode = ml_cell: boundary treatment of a domain face in the active direction.
// interior: periodic or box boundary (ghost cells); wall (foextrap): image, a particle leaving
// through the wall comes back in the same step; reservoir (ext_dir, empty): nothing arrives.
enum struct CellFaceBC : int { interior = 0, wall = 1, reservoir = 2 };

CellFaceBC CellFaceType (int bc_type)
{
    if (bc_type == amrex::BCType::foextrap) { return CellFaceBC::wall; }
    if (bc_type == amrex::BCType::ext_dir)  { return CellFaceBC::reservoir; }
    return CellFaceBC::interior;
}

// Per-cell model inputs of one box for the cell outflow model, oldest snapshot first, T = hist_count:
//   dens  (ncell, T+1): counts N(t-T), ..., N(t) / input_scale
//   cross (ncell, max(T,1), 4): crossings (d_L, a_L, a_R, d_R) of the past T steps / input_scale
//                               (one zero row when T = 0: the history-0 model ignores it)
//   neff  (ncell): count the base and the chart use;  cscale (ncell): factor on the departures
// Round rule for cells with 0 < N < 1 (run_20 rollout_cell.py, OP_MODE = round): the model sees
// current count 1, past counts and crossings below 1 drawn as 0/1 with that probability (values >= 1
// kept), neff = 1, and the departures are multiplied by cscale = N. Other cells: neff = N, cscale = 1.
// Counts and crossings are in particles; a_L(i) = d_R(i-1), a_R(i) = d_L(i+1) from the ghost cells of
// dep_hist, or from the boundary rule at a domain face.
void PackMLCellInputs (amrex::Box const& bx, int adir, amrex::Real dvol,
                       amrex::Array4<amrex::Real const> const& phi,
                       amrex::Array4<amrex::Real const> const& phi_hist,
                       amrex::Array4<amrex::Real const> const& dep_hist,
                       int hist_count, amrex::Real input_scale,
                       int dom_lo, int dom_hi, CellFaceBC bc_lo, CellFaceBC bc_hi,
                       amrex::Real* dens_ptr, amrex::Real* cross_ptr,
                       amrex::Real* neff_ptr, amrex::Real* cscale_ptr)
{
    const auto lo = amrex::lbound(bx);
    const auto nbox = bx.length3d();
    const int dens_T = hist_count + 1;
    const int cross_T = amrex::max(hist_count, 1);
    const int di = (adir == 0), dj = (adir == 1), dk = (adir == 2);
    const amrex::Real inv_scale = amrex::Real(1.0)/input_scale;

    amrex::ParallelForRNG(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k,
                                                     amrex::RandomEngine const& engine) noexcept
    {
        const int index = (i - lo.x) + nbox[0]*((j - lo.y) + nbox[1]*(k - lo.z));
        const int ia = (adir == 0) ? i : ((adir == 1) ? j : k);
        const bool face_lo = (ia == dom_lo) && (bc_lo != CellFaceBC::interior);
        const bool face_hi = (ia == dom_hi) && (bc_hi != CellFaceBC::interior);

        const amrex::Real N = amrex::max(phi(i,j,k,0)*dvol, amrex::Real(0.0));
        const bool small = (N > amrex::Real(0.0)) && (N < amrex::Real(1.0));
        // round rule: values below 1 -> 0/1 with that probability (small cells only)
        auto rnd = [&] (amrex::Real v) -> amrex::Real {
            if (!small || v >= amrex::Real(1.0)) { return v; }
            return (amrex::Random(engine) < v) ? amrex::Real(1.0) : amrex::Real(0.0);
        };

        amrex::Real* dens = dens_ptr + index*dens_T;
        for (int h = 0; h < hist_count; ++h) {
            dens[h] = rnd(amrex::max(phi_hist(i,j,k,h)*dvol, amrex::Real(0.0)))*inv_scale;
        }
        dens[hist_count] = (small ? amrex::Real(1.0) : N)*inv_scale;

        amrex::Real* cross = cross_ptr + index*cross_T*4;
        if (hist_count == 0) {
            for (int c = 0; c < 4; ++c) { cross[c] = amrex::Real(0.0); }
        }
        for (int h = 0; h < hist_count; ++h) {
            const amrex::Real dL = dep_hist(i,j,k,2*h);
            const amrex::Real dR = dep_hist(i,j,k,2*h+1);
            amrex::Real aL, aR;
            if (face_lo) {
                aL = (bc_lo == CellFaceBC::wall) ? dL : amrex::Real(0.0);
            } else {
                aL = dep_hist(i-di,j-dj,k-dk,2*h+1);
            }
            if (face_hi) {
                aR = (bc_hi == CellFaceBC::wall) ? dR : amrex::Real(0.0);
            } else {
                aR = dep_hist(i+di,j+dj,k+dk,2*h);
            }
            cross[4*h+0] = rnd(dL)*inv_scale;
            cross[4*h+1] = rnd(aL)*inv_scale;
            cross[4*h+2] = rnd(aR)*inv_scale;
            cross[4*h+3] = rnd(dR)*inv_scale;
        }

        neff_ptr[index] = small ? amrex::Real(1.0) : N;
        cscale_ptr[index] = small ? N : amrex::Real(1.0);
    });
}

// flux_mode = ml_cell: departures (d_L, d_R) of every cell, in particles, into dep_new (2 components),
// from the cell outflow model (run_20): base sample x0 (free multinomial of the effective count), Euler
// integration of the flow from t = 0 to 1 with the history encoders run once per box (encode_pair) and
// only the decoder in the loop (velocity_from_memory); history 0 uses forward (DeepONet branch). The
// sample is mapped to departures by the fixed-centre chart, times the round-rule factor cscale.
void FillMLCellDepartures (int adir, amrex::Real dvol,
                           amrex::MultiFab& dep_new,
                           amrex::MultiFab const& phi_old,
                           amrex::MultiFab const* phi_hist,
                           amrex::MultiFab const* dep_hist,
                           amrex::Geometry const& geom,
                           amrex::BCRec const& bc,
                           int hist_count, int flow_steps,
                           torch::jit::script::Module* module,
                           bool use_cuda, amrex::Real input_scale,
                           CellFlowChart const& chart)
{
    if (module == nullptr) {
        amrex::Abort("ML cell flux mode requires a loaded TorchScript model.");
    }
    if (hist_count > 0 && (phi_hist == nullptr || dep_hist == nullptr)) {
        amrex::Abort("ML cell flux mode requires count and departure history buffers.");
    }

    const int dom_lo = geom.Domain().smallEnd(adir);
    const int dom_hi = geom.Domain().bigEnd(adir);
    const CellFaceBC bc_lo = geom.isPeriodic(adir) ? CellFaceBC::interior : CellFaceType(bc.lo(adir));
    const CellFaceBC bc_hi = geom.isPeriodic(adir) ? CellFaceBC::interior : CellFaceType(bc.hi(adir));
    const int dens_T = hist_count + 1;
    const int cross_T = amrex::max(hist_count, 1);
    const int steps = (flow_steps > 0) ? flow_steps : 1;
    const amrex::Real h = amrex::Real(1.0)/static_cast<amrex::Real>(steps);

    for (MFIter mfi(phi_old); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.validbox();
        const int ncell = static_cast<int>(bx.numPts());

        amrex::Gpu::ManagedVector<amrex::Real> dens_buf(ncell * dens_T);
        amrex::Gpu::ManagedVector<amrex::Real> cross_buf(ncell * cross_T * 4);
        amrex::Gpu::ManagedVector<amrex::Real> neff_buf(ncell);
        amrex::Gpu::ManagedVector<amrex::Real> cscale_buf(ncell);
        amrex::Gpu::ManagedVector<amrex::Real> x_buf(ncell * 2);

        PackMLCellInputs(bx, adir, dvol, phi_old.const_array(mfi),
                         (hist_count > 0) ? phi_hist->const_array(mfi) : amrex::Array4<amrex::Real const>{},
                         (hist_count > 0) ? dep_hist->const_array(mfi) : amrex::Array4<amrex::Real const>{},
                         hist_count, input_scale, dom_lo, dom_hi, bc_lo, bc_hi,
                         dens_buf.dataPtr(), cross_buf.dataPtr(), neff_buf.dataPtr(), cscale_buf.dataPtr());

        // base sample in the chart at mu0
        const auto lo = amrex::lbound(bx);
        const auto nbox = bx.length3d();
        auto neff_ptr = neff_buf.dataPtr();
        auto x_ptr = x_buf.dataPtr();
        amrex::ParallelForRNG(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k,
                                                         amrex::RandomEngine const& engine) noexcept
        {
            const int index = (i - lo.x) + nbox[0]*((j - lo.y) + nbox[1]*(k - lo.z));
            double xa, xs;
            cell_flow_base(neff_ptr[index], chart, engine, xa, xs);
            x_ptr[2*index+0] = static_cast<amrex::Real>(xa);
            x_ptr[2*index+1] = static_cast<amrex::Real>(xs);
        });

        amrex::Gpu::synchronize();

        auto opts = torch::TensorOptions().dtype(TorchRealDType());
#ifdef AMREX_USE_CUDA
        if (use_cuda) {
            opts = opts.device(torch::Device(torch::kCUDA, amrex::Gpu::Device::deviceId()));
        } else {
            opts = opts.device(torch::kCPU);
        }
#else
        amrex::ignore_unused(use_cuda);
        opts = opts.device(torch::kCPU);
#endif
        at::Tensor dens_t  = torch::from_blob(dens_buf.dataPtr(),  {ncell, dens_T, 1},  opts).clone();
        at::Tensor cross_t = torch::from_blob(cross_buf.dataPtr(), {ncell, cross_T, 4}, opts).clone();
        at::Tensor x_t     = torch::from_blob(x_buf.dataPtr(),     {ncell, 1, 2},       opts).clone();

        {
            torch::InferenceMode guard;
#if !defined(AMREX_USE_CUDA) && defined(AMREX_USE_OMP)
#pragma omp critical(torch_jit_forward_cpu)
#endif
            {
#ifndef AMREX_USE_CUDA
                ScopedDisableFPExcept no_fpe(amrex::FPExcept::all);
#endif
                if (hist_count > 0) {
                    // history encoders once per box: original and mirrored history
                    auto mem = module->get_method("encode_pair")({dens_t, cross_t}).toTuple();
                    at::Tensor memory      = mem->elements()[0].toTensor();
                    at::Tensor memory_refl = mem->elements()[1].toTensor();
                    auto velocity = module->get_method("velocity_from_memory");
                    for (int s = 0; s < steps; ++s) {
                        at::Tensor time_t = torch::full({ncell, 1, 1}, h*static_cast<amrex::Real>(s), opts);
                        at::Tensor v = velocity({x_t, memory, memory_refl, time_t}).toTensor();
                        x_t = torch::nan_to_num(x_t + h*torch::nan_to_num(v, 0.0, 0.0, 0.0), 0.0, 0.0, 0.0);
                    }
                } else {
                    for (int s = 0; s < steps; ++s) {
                        at::Tensor time_t = torch::full({ncell, 1, 1}, h*static_cast<amrex::Real>(s), opts);
                        at::Tensor v = module->forward({x_t, dens_t, cross_t, time_t}).toTensor();
                        x_t = torch::nan_to_num(x_t + h*torch::nan_to_num(v, 0.0, 0.0, 0.0), 0.0, 0.0, 0.0);
                    }
                }
            }
        }
        x_t = x_t.contiguous();
#ifdef AMREX_USE_CUDA
        // torch and AMReX use different streams: wait for all device work (same as torch::cuda::synchronize,
        // without torch/cuda.h, which the LibTorch 2.11 install used here does not ship)
        if (use_cuda) { AMREX_CUDA_SAFE_CALL(cudaDeviceSynchronize()); }
#endif

        // departures from the chart, times the round-rule factor
        auto out_ptr = x_t.data_ptr<amrex::Real>();
        auto cscale_ptr = cscale_buf.dataPtr();
        auto const& dep = dep_new.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const int index = (i - lo.x) + nbox[0]*((j - lo.y) + nbox[1]*(k - lo.z));
            double dL, dR;
            cell_flow_departures(neff_ptr[index], out_ptr[2*index+0], out_ptr[2*index+1], chart, dL, dR);
            dep(i,j,k,0) = static_cast<amrex::Real>(dL)*cscale_ptr[index];
            dep(i,j,k,1) = static_cast<amrex::Real>(dR)*cscale_ptr[index];
        });
        amrex::Gpu::streamSynchronize();   // the buffers and x_t are released at the end of this iteration
    }
}

// flux_mode = ml_cell: centred DK drift through the face with low index (i,j,k) in direction adir, in particles
// per step, positive from the cell below (index - 1) to the cell above: F = -N_avg dU/dx dt/dx. Zero through a
// wall (no crossing) and through a reservoir face (DK face value phibdry = 0).
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
amrex::Real cell_drift_face (int i, int j, int k, int adir,
                             amrex::Array4<amrex::Real const> const& phi, amrex::Real dvol,
                             amrex::GpuArray<amrex::Real,AMREX_SPACEDIM> const& prob_lo,
                             amrex::GpuArray<amrex::Real,AMREX_SPACEDIM> const& dx,
                             int dom_lo, int dom_hi, CellFaceBC bc_lo, CellFaceBC bc_hi,
                             EnsembleDirection const& ensemble_dir,
                             ExternalPotential const& pot, amrex::Real time, amrex::Real dt)
{
    const int di = (adir == 0), dj = (adir == 1), dk = (adir == 2);
    const int fa = (adir == 0) ? i : ((adir == 1) ? j : k);
    if ((fa == dom_lo && bc_lo != CellFaceBC::interior) ||
        (fa == dom_hi+1 && bc_hi != CellFaceBC::interior)) {
        return amrex::Real(0.0);
    }
    const amrex::Real NL = amrex::max(phi(i-di,j-dj,k-dk,0), amrex::Real(0.0))*dvol;
    const amrex::Real NR = amrex::max(phi(i,j,k,0), amrex::Real(0.0))*dvol;
    const int iv[3] = {i, j, k};
    amrex::Real loc[3] = {amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0)};
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        loc[d] = prob_lo[d] + (iv[d] + ((d == adir) ? amrex::Real(0.0) : amrex::Real(0.5)))*dx[d];
    }
    const amrex::Real grad = external_potential_gradient_component(pot, ensemble_dir, adir, time,
                                                                   loc[0], loc[1], loc[2]);
    return -amrex::Real(0.5)*(NL + NR)*grad*dt/dx[adir];
}

// flux_mode = ml_cell: from the model departures to the face fluxes in direction adir.
// dep (3 comps, 1 ghost): in d_L, d_R of the model (valid cells); out D_L, D_R, the total departures, and
// comp 2 = 1 where the limiter acted. With an external potential each cell exports the drift through its
// faces where it is upwind, and scales all its exports by lambda = min(1, N/M), M = d_L + d_R + drift
// exports. With quantize the cell rounds (D_L, D_R, N - D_L - D_R) jointly: floors, and the remaining
// units by systematic sampling of the fractional parts (sum stays N, expectations kept).
// Faces: J = D_R(below) - D_L(above), positive towards higher index, stored as flux = -J (positive R->L):
// particles with quantize, number-density flux otherwise (advance_phi multiplies by dt*area later).
// dep_hist_new (2 comps): crossings for the history, the diffusive part (lambda d; with quantize the
// rounded total split by stochastic rounding) or the totals (hist_total). Returns the fraction of cells
// with lambda < 1.
amrex::Real AssembleMLCellFluxes (int adir, amrex::Real dvol, amrex::MultiFab& dep,
                                  amrex::MultiFab& dep_hist_new, amrex::MultiFab& flux_dir,
                                  amrex::MultiFab const& phi_old, amrex::Geometry const& geom,
                                  amrex::BCRec const& bc, amrex::Real dt, amrex::Real time,
                                  EnsembleDirection const& ensemble_dir,
                                  ExternalPotential const& external_potential,
                                  bool quantize, bool hist_total)
{
    const int dom_lo = geom.Domain().smallEnd(adir);
    const int dom_hi = geom.Domain().bigEnd(adir);
    const CellFaceBC bc_lo = geom.isPeriodic(adir) ? CellFaceBC::interior : CellFaceType(bc.lo(adir));
    const CellFaceBC bc_hi = geom.isPeriodic(adir) ? CellFaceBC::interior : CellFaceType(bc.hi(adir));
    const int di = (adir == 0), dj = (adir == 1), dk = (adir == 2);
    const auto prob_lo = geom.ProbLoArray();
    const auto dx = geom.CellSizeArray();
    const bool use_pot = external_potential.enabled;
    // number-density flux per particle crossing in one step: 1/(dt * face area)
    const amrex::Real finv = amrex::Real(1.0)/(dt*dvol/dx[adir]);

    for (MFIter mfi(phi_old); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.validbox();
        auto const& phi = phi_old.const_array(mfi);
        auto const& D = dep.array(mfi);
        auto const& hist = dep_hist_new.array(mfi);

        amrex::ParallelForRNG(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k,
                                                         amrex::RandomEngine const& engine) noexcept
        {
            const amrex::Real N = amrex::max(phi(i,j,k,0), amrex::Real(0.0))*dvol;
            amrex::Real dL = D(i,j,k,0), dR = D(i,j,k,1);
            amrex::Real eL = amrex::Real(0.0), eR = amrex::Real(0.0);
            amrex::Real limited = amrex::Real(0.0);
            if (use_pot) {
                const amrex::Real FL = cell_drift_face(i, j, k, adir, phi, dvol, prob_lo, dx,
                                                       dom_lo, dom_hi, bc_lo, bc_hi, ensemble_dir,
                                                       external_potential, time, dt);
                const amrex::Real FR = cell_drift_face(i+di, j+dj, k+dk, adir, phi, dvol, prob_lo, dx,
                                                       dom_lo, dom_hi, bc_lo, bc_hi, ensemble_dir,
                                                       external_potential, time, dt);
                eL = amrex::max(-FL, amrex::Real(0.0));
                eR = amrex::max( FR, amrex::Real(0.0));
                const amrex::Real M = dL + dR + eL + eR;
                if (M > N) {
                    const amrex::Real lam = N/M;
                    dL *= lam; dR *= lam; eL *= lam; eR *= lam;
                    limited = amrex::Real(1.0);
                }
            }
            amrex::Real DL = dL + eL, DR = dR + eR;
            amrex::Real hL = hist_total ? DL : dL;
            amrex::Real hR = hist_total ? DR : dR;

            if (quantize) {
                const amrex::Real Nr = std::floor(N + amrex::Real(0.5));
                if (DL + DR > Nr) {
                    const amrex::Real s = Nr/(DL + DR);
                    DL *= s; DR *= s;
                }
                amrex::Real iL = std::floor(DL), iR = std::floor(DR);
                const amrex::Real S = Nr - DL - DR;
                const int left = static_cast<int>(Nr - iL - iR - std::floor(S) + amrex::Real(0.5));
                const amrex::Real c1 = DL - iL;
                const amrex::Real c2 = c1 + (DR - iR);
                const amrex::Real u = amrex::Random(engine);
                for (int m = 0; m < left; ++m) {
                    const amrex::Real pos = u + m;
                    if (pos < c1)      { iL += amrex::Real(1.0); }
                    else if (pos < c2) { iR += amrex::Real(1.0); }
                }
                // history: rounded totals, or their diffusive share by stochastic rounding
                if (hist_total) {
                    hL = iL; hR = iR;
                } else {
                    const amrex::Real tL = (DL > amrex::Real(0.0)) ? iL*dL/(dL + eL) : amrex::Real(0.0);
                    const amrex::Real tR = (DR > amrex::Real(0.0)) ? iR*dR/(dR + eR) : amrex::Real(0.0);
                    hL = std::floor(tL) + ((amrex::Random(engine) < tL - std::floor(tL)) ? amrex::Real(1.0) : amrex::Real(0.0));
                    hR = std::floor(tR) + ((amrex::Random(engine) < tR - std::floor(tR)) ? amrex::Real(1.0) : amrex::Real(0.0));
                }
                DL = iL; DR = iR;
            }
            D(i,j,k,0) = DL;
            D(i,j,k,1) = DR;
            D(i,j,k,2) = limited;
            hist(i,j,k,0) = hL;
            hist(i,j,k,1) = hR;
        });
    }

    dep.FillBoundary(geom.periodicity());

    for (MFIter mfi(phi_old); mfi.isValid(); ++mfi)
    {
        const Box& fbx = amrex::surroundingNodes(mfi.validbox(), adir);
        auto const& D = dep.const_array(mfi);
        auto const& flux = flux_dir.array(mfi);

        amrex::ParallelFor(fbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const int fa = (adir == 0) ? i : ((adir == 1) ? j : k);
            amrex::Real J;
            if (fa == dom_lo && bc_lo != CellFaceBC::interior) {
                // wall: the departure comes back (no crossing); reservoir: it leaves, nothing arrives
                J = (bc_lo == CellFaceBC::wall) ? amrex::Real(0.0) : -D(i,j,k,0);
            } else if (fa == dom_hi+1 && bc_hi != CellFaceBC::interior) {
                J = (bc_hi == CellFaceBC::wall) ? amrex::Real(0.0) : D(i-di,j-dj,k-dk,1);
            } else {
                J = D(i-di,j-dj,k-dk,1) - D(i,j,k,0);
            }
            flux(i,j,k,0) = quantize ? -J : -J*finv;
        });
    }

    const amrex::Real ncell = static_cast<amrex::Real>(geom.Domain().numPts());
    return use_pot ? dep.sum(2)/ncell : amrex::Real(0.0);
}

void FillStudentTStochFluxDir (int dir,
                               amrex::MultiFab& stochFlux_dir,
                               amrex::Geometry const& geom,
                               amrex::Real df, amrex::Real loc, amrex::Real scale)
{
    for (MFIter mfi(stochFlux_dir); mfi.isValid(); ++mfi)
    {
        const Box& fbx = mfi.nodaltilebox(dir);
        auto const& stoch = stochFlux_dir.array(mfi);
        amrex::Real df_copy = df;
        amrex::Real loc_copy = loc;
        amrex::Real scale_copy = scale;
        amrex::ParallelForRNG(fbx, [=] AMREX_GPU_DEVICE (int i, int j, int k,
                                                        amrex::RandomEngine const& engine) noexcept
        {
            amrex::Real z = amrex::RandomNormal(0.0_rt, 1.0_rt, engine);
            amrex::Real u = amrex::RandomGamma(0.5_rt * df_copy, 2.0_rt, engine);
            amrex::Real t = z / std::sqrt(u / df_copy);
            stoch(i,j,k,0) = t * scale_copy + loc_copy;
        });
    }
}

}

void advance_phi (MultiFab& phi_old,
                  MultiFab& phi_new,
                  Array<MultiFab, AMREX_SPACEDIM>& flux,
                  Array<MultiFab, AMREX_SPACEDIM>& stochFlux,
                  Real dt,
                  Real time,
                  Real /*npts_scale*/,
                  Geometry const& geom,
                  Vector<BCRec> const& BoundaryCondition,
                  Vector<int> const& a_ensemble_dir,
                  ExternalPotential const& external_potential,
                  Real a_d_spde,
                  MLFluxContext const* ml_ctx)
{
    int Ncomp = phi_old.nComp();

    AMREX_D_TERM(const Real dxinv = geom.InvCellSize(0);,
                 const Real dyinv = geom.InvCellSize(1);,
                 const Real dzinv = geom.InvCellSize(2););
    AMREX_D_TERM(Real dvol = dxinv, *dyinv, *dzinv);
    dvol = Real(1.)/dvol;

    const Box& domain_bx = geom.Domain();
    const auto dom_lo = lbound(domain_bx);
    const auto dom_hi = ubound(domain_bx);
    const auto prob_lo = geom.ProbLoArray();
    EnsembleDirection ensemble_dir{
        AMREX_D_DECL(a_ensemble_dir[0], a_ensemble_dir[1], a_ensemble_dir[2])};

    //Real variance = dxinv*dyinv/(npts_scale*dt);
    Real variance = dxinv*dyinv/dt;

#if(AMREX_SPACEDIM > 2)
    variance *=dzinv;
#endif

    const bool use_ml = (ml_ctx != nullptr && ml_ctx->mode == FluxMode::ml);
    const bool use_ml_cell = (ml_ctx != nullptr && ml_ctx->mode == FluxMode::ml_cell);
    if (use_ml_cell) {
        // cell outflow model along the single non-ensemble direction: departures per cell, then the
        // drift, limiter, rounding and face fluxes (flux[adir]; the other directions stay zero)
        int adir = 0;
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            if (a_ensemble_dir[d] == 0) { adir = d; }
        }
        if (ml_ctx->dep_hist_new == nullptr) {
            amrex::Abort("ML cell flux mode requires an output buffer for the history crossings.");
        }
        MultiFab dep(phi_old.boxArray(), phi_old.DistributionMap(), 3, 1);
        dep.setVal(amrex::Real(0.0));
        FillMLCellDepartures(adir, dvol, dep, phi_old, ml_ctx->phi_hist, ml_ctx->dep_hist, geom,
                             BoundaryCondition[0], ml_ctx->hist_count, ml_ctx->flow_steps,
                             ml_ctx->module, ml_ctx->use_cuda, ml_ctx->ml_input_scale, ml_ctx->chart);
        const amrex::Real frac = AssembleMLCellFluxes(adir, dvol, dep, *ml_ctx->dep_hist_new, flux[adir],
                                                      phi_old, geom, BoundaryCondition[0], dt, time,
                                                      ensemble_dir, external_potential,
                                                      ml_ctx->quantize_ml_output, ml_ctx->hist_total);
        if (ml_ctx->limited_frac != nullptr) { *ml_ctx->limited_frac = frac; }
        if (ml_ctx->dep_total != nullptr) {
            MultiFab::Copy(*ml_ctx->dep_total, dep, 0, 0, 2, 0);
        }
    } else if (!use_ml) {
        // Fill stochFlux with random numbers (can skip density component 0)
        for (int d=0;d<AMREX_SPACEDIM;d++) {
            MultiFabFillRandom(stochFlux[d], 0, variance, geom);
        }
    } else {
        if (ml_ctx->history_len > 0) {
            if (ml_ctx->phi_hist == nullptr) {
                amrex::Abort("ML flux mode requires history buffers.");
            }
            for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                if (ml_ctx->flux_hist[d] == nullptr) {
                    amrex::Abort("ML flux mode requires flux history buffers for all directions.");
                }
            }
        }
        for (int d=0; d<AMREX_SPACEDIM; ++d) {
            // Apply ML model only along non-ensemble directions
            if (a_ensemble_dir[d] == 0) {
            	FillStudentTStochFluxDir(d, stochFlux[d], geom,
            	                         ml_ctx->t_df, ml_ctx->t_loc, ml_ctx->t_scale);
            	FillMLStochFluxDir(d, dvol, stochFlux[d], phi_old, ml_ctx->phi_hist,
            	                   ml_ctx->flux_hist[d], geom, ml_ctx->hist_count,
            	                   ml_ctx->history_len,
            	                   ml_ctx->flow_steps, ml_ctx->flow_t0, ml_ctx->flow_t1,
            	                   ml_ctx->module, ml_ctx->use_cuda,
            	                   ml_ctx->ml_input_scale,
            	                   ml_ctx->ml_output_mn_fctr,
            	                   ml_ctx->ml_output_std_fctr,
            	                   ml_ctx->quantize_ml_output,
            	                   external_potential.enabled);
            	// Keep shared faces/nodes consistent across ranks.
            	stochFlux[d].OverrideSync(geom.periodicity());
            }
        }
    }

    const BCRec& bc = BoundaryCondition[0];

    bool quantize_fluxes = ((use_ml || use_ml_cell) && ml_ctx->quantize_ml_output);

    // Compute fluxes one grid at a time
    for ( MFIter mfi(phi_old); mfi.isValid(); ++mfi )
    {
        const Box& xbx = mfi.nodaltilebox(0);
        auto const& fluxx = flux[0].array(mfi);
        const Box& ybx = mfi.nodaltilebox(1);
        auto const& fluxy = flux[1].array(mfi);
#if (AMREX_SPACEDIM > 2)
        const Box& zbx = mfi.nodaltilebox(2);
        auto const& fluxz = flux[2].array(mfi);
#endif
        auto const& stochfluxx = stochFlux[0].array(mfi);
        auto const& stochfluxy = stochFlux[1].array(mfi);
#if (AMREX_SPACEDIM > 2)
        auto const& stochfluxz = stochFlux[2].array(mfi);
#endif
        const Box& bx = mfi.validbox();
        const auto lo = lbound(bx);
        const auto hi = ubound(bx);

        auto const& phi = phi_old.array(mfi);

        if (a_ensemble_dir[0] == 0 && !use_ml_cell) {
            if (quantize_fluxes) {
                amrex::ParallelForRNG(xbx,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k,
                               amrex::RandomEngine const& engine)
                    {
                        compute_flux_x_quantized(i,j,k,fluxx,stochfluxx,phi,
                                                 prob_lo,
                                                 ensemble_dir,
                                                 AMREX_D_DECL(dxinv, dyinv, dzinv), dt, time,
                                                 lo.x, hi.x, dom_lo.x, dom_hi.x,
                                                 bc.lo(0), bc.hi(0), Ncomp,
                                                 external_potential, a_d_spde,
                                                 use_ml ? FluxMode::ml : FluxMode::gaussian,
                                                 engine);
                    });
            } else {
                amrex::ParallelFor(xbx,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        compute_flux_x(i,j,k,fluxx,stochfluxx,phi,
                                       prob_lo,
                                       ensemble_dir,
                                       AMREX_D_DECL(dxinv, dyinv, dzinv), dt, time,
                                       lo.x, hi.x, dom_lo.x, dom_hi.x, bc.lo(0), bc.hi(0),Ncomp,
                                       external_potential, a_d_spde,
                                       use_ml ? FluxMode::ml : FluxMode::gaussian);
                    });
            }
        }

        if (a_ensemble_dir[1] == 0 && !use_ml_cell) {
            if (quantize_fluxes) {
                amrex::ParallelForRNG(ybx,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k,
                               amrex::RandomEngine const& engine)
                    {
                        compute_flux_y_quantized(i,j,k,fluxy,stochfluxy,phi,
                                                 prob_lo,
                                                 ensemble_dir,
                                                 AMREX_D_DECL(dxinv, dyinv, dzinv), dt, time,
                                                 lo.y, hi.y, dom_lo.y, dom_hi.y,
                                                 bc.lo(1), bc.hi(1), Ncomp,
                                                 external_potential, a_d_spde,
                                                 use_ml ? FluxMode::ml : FluxMode::gaussian,
                                                 engine);
                    });
            } else {
                amrex::ParallelFor(ybx,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        compute_flux_y(i,j,k,fluxy,stochfluxy,phi,
                                       prob_lo,
                                       ensemble_dir,
                                       AMREX_D_DECL(dxinv, dyinv, dzinv), dt, time,
                                       lo.y, hi.y, dom_lo.y, dom_hi.y, bc.lo(1), bc.hi(1),Ncomp,
                                       external_potential, a_d_spde,
                                       use_ml ? FluxMode::ml : FluxMode::gaussian);
                    });
            }
        }
#if (AMREX_SPACEDIM > 2)
        if (a_ensemble_dir[2] == 0 && !use_ml_cell) {
            if (quantize_fluxes) {
                amrex::ParallelForRNG(zbx,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k,
                               amrex::RandomEngine const& engine)
                    {
                        compute_flux_z_quantized(i,j,k,fluxz,stochfluxz,phi,
                                                 prob_lo,
                                                 ensemble_dir,
                                                 AMREX_D_DECL(dxinv, dyinv, dzinv), dt, time,
                                                 lo.z, hi.z, dom_lo.z, dom_hi.z,
                                                 bc.lo(2), bc.hi(2), Ncomp,
                                                 external_potential, a_d_spde,
                                                 use_ml ? FluxMode::ml : FluxMode::gaussian,
                                                 engine);
                    });
            } else {
                amrex::ParallelFor(zbx,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        compute_flux_z(i,j,k,fluxz,stochfluxz,phi,
                                       prob_lo,
                                       ensemble_dir,
                                       AMREX_D_DECL(dxinv, dyinv, dzinv), dt, time,
                                       lo.z, hi.z, dom_lo.z, dom_hi.z, bc.lo(2), bc.hi(2),Ncomp,
                                       external_potential, a_d_spde,
                                       use_ml ? FluxMode::ml : FluxMode::gaussian);
                    });
            }
        }
#endif
    }

    // Perform an OverrideSync if quantization was performed
    if (quantize_fluxes) {
        flux[0].OverrideSync(geom.periodicity());
        flux[1].OverrideSync(geom.periodicity());
#if (AMREX_SPACEDIM == 3)
        flux[2].OverrideSync(geom.periodicity());
#endif
    }
    // Advance the solution one grid at a time
    for ( MFIter mfi(phi_old); mfi.isValid(); ++mfi )
    {
        const Box& vbx = mfi.validbox();
        auto const& fluxx = flux[0].array(mfi);
        auto const& fluxy = flux[1].array(mfi);
#if (AMREX_SPACEDIM > 2)
        auto const& fluxz = flux[2].array(mfi);
#endif
        auto const& phiOld = phi_old.array(mfi);
        auto const& phiNew = phi_new.array(mfi);
        if (quantize_fluxes) {
            amrex::ParallelFor(vbx,
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                update_phi_quantized(i,j,k,phiOld,phiNew,
                           AMREX_D_DECL(fluxx,fluxy,fluxz),
                           dt,
                           AMREX_D_DECL(dxinv,dyinv,dzinv),
                           Ncomp);
            });
        }
        else {
            amrex::ParallelFor(vbx,
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                update_phi(i,j,k,phiOld,phiNew,
                           AMREX_D_DECL(fluxx,fluxy,fluxz),
                           dt,
                           AMREX_D_DECL(dxinv,dyinv,dzinv),
                           Ncomp);
            });
        }
    }

    if (!quantize_fluxes) {
        Real dx, dy, dz = 1.;
        AMREX_D_TERM(dx = geom.CellSize(0);,
                     dy = geom.CellSize(1);,
                     dz = geom.CellSize(2););

        // Compute fluxes one grid at a time
        for ( MFIter mfi(phi_old); mfi.isValid(); ++mfi )
        {
            const Box& xbx = mfi.nodaltilebox(0);
            const Box& ybx = mfi.nodaltilebox(1);

            auto const& fluxx = flux[0].array(mfi);
            auto const& fluxy = flux[1].array(mfi);

            amrex::ParallelFor(xbx, Ncomp,
                [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
                {
                     fluxx(i,j,k,n) *= dt * dy * dz;
                });

            amrex::ParallelFor(ybx, Ncomp,
                [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
                {
                     fluxy(i,j,k,n) *= dt * dx * dz;
                });

#if (AMREX_SPACEDIM > 2)
            const Box& zbx = mfi.nodaltilebox(2);
            auto const& fluxz = flux[2].array(mfi);
            amrex::ParallelFor(zbx, Ncomp,
                [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
                {
                     fluxz(i,j,k,n) *= dt * dx * dy;
                });
#endif
        }
    }
}
