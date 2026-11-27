#include <AmrCoreAdv.H>
#include <Kernels.H>
#include <myfunc.H>

using namespace amrex;

// plot_departures: store the net face fluxes of this step as two cell-centred components,
// 0 = flux through the low face, 1 = flux through the high face of the cell (active direction),
// in particles crossing in the +direction during the step. After advance_phi every flux mode leaves
// fluxes[adir] = -(that number): unquantized fluxes (gaussian, ml, and ml_cell, which writes -J/(dt*area))
// are rescaled by dt*area at the end of advance_phi; quantized fluxes are particle counts already
// (update_phi_quantized: phi_new = phi_old + (F_hi - F_lo)/vol).
void
AmrCoreAdv::CaptureSPDEFaceFluxes (int lev, Array<MultiFab, AMREX_SPACEDIM> const& fluxes)
{
    if (!m_flux_last.ok() || m_flux_last.boxArray() != grids[lev] || m_flux_last.DistributionMap() != dmap[lev]) {
        m_flux_last.define(grids[lev], dmap[lev], 2, 0);
    }
    const int adir = ActiveDir();
    const int di = (adir == 0) ? 1 : 0;
    const int dj = (adir == 1) ? 1 : 0;
    const int dk = (adir == 2) ? 1 : 0;
    for (MFIter mfi(m_flux_last); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.validbox();
        auto const& F = fluxes[adir].const_array(mfi);   // nodal in adir: both faces of every valid cell
        auto const& out = m_flux_last.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            out(i,j,k,0) = -F(i,j,k,0);
            out(i,j,k,1) = -F(i+di,j+dj,k+dk,0);
        });
    }
}

// Advance a single level for a single time step, updates flux registers
void
AmrCoreAdv::AdvancePhiAtLevel (int lev, Real time, Real dt_lev, int /*iteration*/, int /*ncycle*/)
{
    Array<MultiFab, AMREX_SPACEDIM> fluxes;
    Array<MultiFab, AMREX_SPACEDIM> stochFluxes;
    for (int i = 0; i < AMREX_SPACEDIM; ++i)
    {
        BoxArray ba = grids[lev];
        ba.surroundingNodes(i);
        fluxes[i].define(ba, dmap[lev], phi_new[lev].nComp(), 0);
        fluxes[i].setVal(amrex::Real(0.));
        stochFluxes[i].define(ba, dmap[lev], phi_new[lev].nComp(), 0);
        stochFluxes[i].setVal(amrex::Real(0.));
    }

    phi_old[lev].FillBoundary(Geom(lev).periodicity());

    // We do this here so we can print the FABs for debugging
    phi_new[lev].setVal(amrex::Real(0.0));

    MLFluxContext ml_ctx;
    amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM> flux_hist_ptrs;
    if (m_flux_mode == FluxMode::ml) {
        ml_ctx.mode = FluxMode::ml;
        ml_ctx.history_len = m_ml_history_len;
        ml_ctx.history_ngrow = m_ml_history_ngrow;
        ml_ctx.hist_count = m_ml_hist_count[lev];
        ml_ctx.flow_steps = m_ml_flow_steps;
        ml_ctx.flow_t0 = m_ml_flow_t0;
        ml_ctx.flow_t1 = m_ml_flow_t1;
        ml_ctx.t_df = m_ml_t_df;
        ml_ctx.t_loc = m_ml_t_loc;
        ml_ctx.t_scale = m_ml_t_scale;
        ml_ctx.ml_input_scale = m_ml_input_scale;
        ml_ctx.ml_output_mn_fctr = m_ml_output_mn_fctr;
        ml_ctx.ml_output_std_fctr = m_ml_output_std_fctr;
        ml_ctx.quantize_ml_output = m_quantize_ml_output;
        ml_ctx.module = m_ml_module.get();
        ml_ctx.use_cuda = m_ml_use_cuda;
        if (m_ml_history_len > 0) {
            if (!m_phi_hist[lev]) {
                amrex::Abort("ML flux mode requires phi history buffers.");
            }
            ml_ctx.phi_hist = m_phi_hist[lev].get();
            for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                if (!m_flux_hist[lev][d]) {
                    amrex::Abort("ML flux mode requires flux history buffers for all directions.");
                }
                flux_hist_ptrs[d] = m_flux_hist[lev][d].get();
            }
            ml_ctx.flux_hist = flux_hist_ptrs;

            m_phi_hist[lev]->FillBoundary(Geom(lev).periodicity());
            for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                // Ensure shared faces are consistent before feeding ML.
                m_flux_hist[lev][d]->OverrideSync(Geom(lev).periodicity());
            }
        }
    }

    MultiFab dep_hist_new;
    Real ml_cell_limited_frac = Real(0.);
    if (m_flux_mode == FluxMode::ml_cell) {
        ml_ctx.mode = FluxMode::ml_cell;
        ml_ctx.history_len = m_ml_history_len;
        ml_ctx.history_ngrow = m_ml_history_ngrow;
        ml_ctx.hist_count = m_ml_hist_count[lev];
        ml_ctx.flow_steps = m_ml_flow_steps;
        ml_ctx.ml_input_scale = m_ml_input_scale;
        ml_ctx.quantize_ml_output = m_quantize_ml_output;
        ml_ctx.module = m_ml_module.get();
        ml_ctx.use_cuda = m_ml_use_cuda;
        ml_ctx.chart = MakeCellFlowChart(m_ml_cell_p0);
        ml_ctx.hist_total = m_ml_cell_hist_total;
        if (m_ml_history_len > 0) {
            if (!m_phi_hist[lev] || !m_dep_hist[lev]) {
                amrex::Abort("ML cell flux mode requires count and departure history buffers.");
            }
            m_phi_hist[lev]->FillBoundary(Geom(lev).periodicity());
            m_dep_hist[lev]->FillBoundary(Geom(lev).periodicity());
            ml_ctx.phi_hist = m_phi_hist[lev].get();
            ml_ctx.dep_hist = m_dep_hist[lev].get();
        }
        dep_hist_new.define(grids[lev], dmap[lev], 2, 0);
        ml_ctx.dep_hist_new = &dep_hist_new;
        ml_ctx.limited_frac = &ml_cell_limited_frac;
        if (m_plot_departures) {
            if (!m_dep_last.ok() || m_dep_last.boxArray() != grids[lev] || m_dep_last.DistributionMap() != dmap[lev]) {
                m_dep_last.define(grids[lev], dmap[lev], 2, 0);
            }
            ml_ctx.dep_total = &m_dep_last;
        }
    }

    advance_phi(phi_old[lev], phi_new[lev], fluxes, stochFluxes, dt_lev,
            time, npts_scale, geom[lev], bcs,
            m_ensemble_dir, m_external_potential,
            m_d_spde, UsesMLModel() ? &ml_ctx : nullptr);

    CaptureSPDEFaceFluxProfile(lev, fluxes);
    if (m_plot_departures) {
        CaptureSPDEFaceFluxes(lev, fluxes);
    }

    if (m_flux_mode == FluxMode::ml_cell) {
        // departures first: UpdateMLPhiHistory advances the history count
        UpdateMLCellDepHistory(lev, dep_hist_new);
        if (ml_cell_limited_frac > Real(0.)) {
            amrex::Print() << "ml_cell: limiter active in a fraction " << ml_cell_limited_frac
                           << " of the cells at time " << time << "\n";
        }
    }
    if (UsesMLModel()) {
        UpdateMLPhiHistory(lev);
    }

    // Increment or decrement the flux registers by area and time-weighted fluxes
    // Note that the fluxes have already been scaled by dt and area
    // In this example we are solving phi_t = -div(+F)
    // The fluxes contain, e.g., F_{i+1/2,j} = (phi*u)_{i+1/2,j}
    // Keep this in mind when considering the different sign convention for updating
    // the flux registers from the coarse or fine grid perspective
    // NOTE: the flux register associated with flux_reg[lev] is associated
    // with the lev/lev-1 interface (and has grid spacing associated with lev-1)
    if (do_reflux) {
        if (flux_reg[lev+1]) {
            for (int i = 0; i < AMREX_SPACEDIM; ++i) {
                // update the lev+1/lev flux register (index lev+1)
                flux_reg[lev+1]->CrseInit(fluxes[i],i,0,0,fluxes[i].nComp(),amrex::Real(1.0));
            }
        }
        if (flux_reg[lev]) {
            for (int i = 0; i < AMREX_SPACEDIM; ++i) {
                // update the lev/lev-1 flux register (index lev)
                flux_reg[lev]->FineAdd(fluxes[i],i,0,0,fluxes[i].nComp(),amrex::Real(-1.0));
            }
        }
    }
}
