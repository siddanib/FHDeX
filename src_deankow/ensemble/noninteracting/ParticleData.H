#ifndef _PARTICLE_DATA_H_
#define _PARTICLE_DATA_H_

#include <string>
#include <iostream>

// #include <IndexDefines.H>
#include <AMReX_Particles.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_Math.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_BCRec.H>

#include <StochasticPC.H>

/**
 * Container holding many of the particle-related data and options
 */

struct ParticleData {
  public:
    struct FaceFluxDiagnosticsConfig {
        bool enabled = false;
        amrex::Real face_x = amrex::Real(0.0);
    };

    void init_particle_params(int max_level, int ensemble_dir_exists,
                              ExternalPotential const& external_potential)
    {
        amrex::ParmParse pp(pp_prefix);
        m_external_potential = external_potential;

        use_particles = 0;
        multilevel_run = 1;
        pp.query("use_particles", use_particles);

        if (use_particles) {
            if (max_level == 0) {
                multilevel_run = 0;
            } else if (max_level == 1) {
                multilevel_run = 1;
            } else {
                amrex::Abort("When using particles you must have max_level == 0 or max_level == 1");
            }
        }

        if (ensemble_dir_exists && max_level != 0) {
            amrex::Abort("When using particles in ensemble mode you must have max_level == 0");
        }

        if (ensemble_dir_exists) {
            amrex::ParmParse pp_ens;
            // read in if a direction is ensemble direction
            pp_ens.queryarr("is_ensemble_dir", m_ensemble_dir, 0, AMREX_SPACEDIM);
            pp_ens.query("remove_particle_history", m_remove_particle_history);
            pp_ens.query("remove_hist_freq", m_remove_hist_freq);
        }
    }

    void init_particles(amrex::ParGDBBase* a_gdb, const amrex::BoxArray& grown_fba,
                        amrex::MultiFab& phi_crse, amrex::MultiFab& phi_fine,
                        amrex::Real time)
    {
        // Initialize stochastic particles and phi at level 1
        if (use_particles && multilevel_run) {
            const amrex::Geometry& geom_fine = a_gdb->Geom(1);
            const auto dx_fine = geom_fine.CellSize();
#if (AMREX_SPACEDIM == 2)
            amrex::Real cell_vol_fine = dx_fine[0]*dx_fine[1];
#else
            amrex::Real cell_vol_fine = dx_fine[0]*dx_fine[1]*dx_fine[2];
#endif

            // **********************************************************************
            // Define the particle class with the default gdb, then change the particle
            //        boxArray (and DM) to be the grown ba and associated dm
            // **********************************************************************
            stochastic_particles = std::make_unique<StochasticPC>(a_gdb);
            stochastic_particles->SetParticleBoxArray(1,grown_fba);
            amrex::DistributionMapping grown_dm { grown_fba, amrex::ParallelDescriptor::NProcs() };
            stochastic_particles->SetParticleDistributionMap(1,grown_dm);

            // **********************************************************************
            // Fill a temporary phi_grown with phi from "coarse" level
            // **********************************************************************
            amrex::MultiFab phi_grown(grown_fba, grown_dm, 1, 0);
            phi_crse.FillBoundary(geom_fine.periodicity());
            phi_grown.ParallelCopy(phi_crse,0,0,1,1,0,geom_fine.periodicity());

            // **********************************************************************
            // Use this grown boxArray to hold the particles
            // **********************************************************************
            stochastic_particles->InitParticles(phi_grown, m_external_potential,
                                                m_ensemble_dir, time);

            amrex::Print() << "Before Removal we have  " << stochastic_particles->TotalNumberOfParticles() <<
                              " stochastic particles." << std::endl;

            // **********************************************************************
            // Remove particles not in the real fine boxArray
            // **********************************************************************
            stochastic_particles->RemoveParticlesNotInBA(phi_fine.boxArray());

            // **********************************************************************
            // Redistribute so every particle is now in the "correct" place
            // **********************************************************************
            stochastic_particles->Redistribute();
            amrex::Print() << "Initialized " << stochastic_particles->TotalNumberOfParticles() <<
                              " stochastic particles." << std::endl;

            // **********************************************************************
            // Define phi at level 1 from the particle count
            // **********************************************************************
            int lev = 1;
            phi_fine.setVal(amrex::Real(0.0));
            stochastic_particles->Increment(phi_fine, lev);
            phi_fine.mult(1./cell_vol_fine);
            amrex::Print() << "Used the particle locations to define phi at level 1 " << std::endl;
        }
    }

    // This version initializes particles at level 0
    // Particles are created using comp_id = 0 of phi_crse,
    // but comp_id = 1 is again reset based on the initialized particles
    void init_particles(amrex::ParGDBBase* a_gdb, amrex::MultiFab& phi_crse,
                        amrex::Real time)
    {
        const int lev = 0;
        // The component of phi_crse that will be modified based on Particles
        const int comp_id = 1;
        // Initialize stochastic particles at level 0
        if (use_particles && multilevel_run == 0) {
            const amrex::Geometry& geom_crse = a_gdb->Geom(lev);
            const auto dx_crse = geom_crse.CellSize();
#if (AMREX_SPACEDIM == 2)
            amrex::Real cell_vol_crse = dx_crse[0]*dx_crse[1];
#else
            amrex::Real cell_vol_crse = dx_crse[0]*dx_crse[1]*dx_crse[2];
#endif
            // **********************************************************************
            // Define the particle class with the default gdb
            // **********************************************************************
            stochastic_particles = std::make_unique<StochasticPC>(a_gdb);
            // **********************************************************************
            // Use phi_crse to hold the particles
            // **********************************************************************
            stochastic_particles->InitParticles(phi_crse, m_external_potential,
                                                m_ensemble_dir, time, lev);
            // **********************************************************************
            // Redistribute so every particle is in the "correct" place
            // **********************************************************************
            stochastic_particles->Redistribute();
            // **********************************************************************
            // Remove particles that are not in the valid boxArray
            // **********************************************************************
            stochastic_particles->RemoveParticlesNotInBA(phi_crse.boxArray(), lev);
            // **********************************************************************
            // Define comp_id = 1 of phi_crse based on particles
            // **********************************************************************
            amrex::MultiFab phi_from_ptcls(phi_crse, amrex::make_alias, comp_id, 1);
            phi_from_ptcls.setVal(amrex::Real(0.));
            stochastic_particles->Increment(phi_from_ptcls, lev);
            phi_from_ptcls.FillBoundary(a_gdb->Geom(lev).periodicity());
            phi_from_ptcls.mult(1./cell_vol_crse);
            amrex::Print() << "Initialized " << stochastic_particles->TotalNumberOfParticles() <<
                              " stochastic particles on level = 0." << std::endl;
            // Recorrecting comp=0 using comp=1
            amrex::MultiFab::Copy(phi_crse, phi_from_ptcls,0,0,1,phi_crse.nGrow());
        }
    }

    void regrid_particles(const amrex::BoxArray& new_fine_ba, const amrex::BoxArray& new_ungrown_ba,
                          const amrex::BoxArray& old_fine_ba, amrex::MultiFab& phi_fine,
                          amrex::Real time)
    {
        amrex::DistributionMapping new_ungrown_dm { new_ungrown_ba, amrex::ParallelDescriptor::NProcs() };
        stochastic_particles->SetParticleBoxArray(1, new_ungrown_ba);
        stochastic_particles->SetParticleDistributionMap(1, new_ungrown_dm);

        stochastic_particles->Redistribute();
        stochastic_particles->RemoveParticlesAtLevel(0);
        amrex::Real factor = m_factor;
        stochastic_particles->AddParticles(phi_fine, old_fine_ba, factor,
                                           m_external_potential, m_ensemble_dir, time);
        phi_fine.setVal(amrex::Real(0.0));
        const int lev = 1;
        const auto dx = stochastic_particles->Geom(lev).CellSizeArray();

#if (AMREX_SPACEDIM == 2)
    const amrex::Real cell_vol = dx[0]*dx[1];
#else
    const amrex::Real cell_vol = dx[0]*dx[1]*dx[2];
#endif
        stochastic_particles->Increment(phi_fine, lev);
        phi_fine.mult(1./cell_vol);

        amrex::DistributionMapping new_dm { new_fine_ba, amrex::ParallelDescriptor::NProcs() };
        stochastic_particles->SetParticleBoxArray(1, new_fine_ba);
        stochastic_particles->SetParticleDistributionMap(1, new_dm);
    }

    void writePlotFile (const std::string& a_fname, amrex::MultiFab const& phi_fine) const
    {
        if (use_particles && multilevel_run) {
            bool is_checkpoint = false;
            amrex::MultiFab phi_grown(stochastic_particles->ParticleBoxArray(1),
                                      stochastic_particles->ParticleDistributionMap(1),1,0);
            const amrex::Geometry& geom_fine = stochastic_particles->GetParGDB()->Geom(1);
            phi_grown.ParallelCopy(phi_fine,0,0,1,1,0,geom_fine.periodicity());
            stochastic_particles->ColorParticlesWithPhi(phi_grown);
            stochastic_particles->Checkpoint( a_fname, "particles", is_checkpoint, particle_varnames );
        }
    }

    void Checkpoint (const std::string& a_fname) const
    {
        if (use_particles) {
            bool is_checkpoint = true;
            stochastic_particles->Checkpoint(a_fname, "stochastic_particles", is_checkpoint, particle_varnames);
        }
    }

    void Restart(amrex::ParGDBBase* a_gdb, std::string& restart_file)
    {
        if (use_particles) {
            stochastic_particles = std::make_unique<StochasticPC>(a_gdb);
            std::string particle_file("stochastic_particles");
            stochastic_particles->Restart(restart_file, particle_file);
        }
    }

    void ConfigureFaceFluxDiagnostics(FaceFluxDiagnosticsConfig const& config)
    {
        m_face_flux_diag = config;
    }

    void BeginFaceFluxDiagnostics(int lev, amrex::Real dt_lev)
    {
        amrex::ignore_unused(lev, dt_lev);
        if (!m_face_flux_diag.enabled || !stochastic_particles) {
            return;
        }

        const int ny = stochastic_particles->Geom(lev).Domain().length(1);
        m_particle_face_flux_profile.assign(ny, amrex::Real(0.0));
    }

    void EndFaceFluxDiagnostics(int lev, amrex::Real dt_lev)
    {
        if (!m_face_flux_diag.enabled) {
            return;
        }

        if (!stochastic_particles) {
            return;
        }

        const amrex::Geometry& geom = stochastic_particles->Geom(lev);
        const auto problo = geom.ProbLoArray();
        const auto probhi = geom.ProbHiArray();
        const auto dx = geom.CellSizeArray();
        const amrex::Box& domain = geom.Domain();
        const int ny = domain.length(1);
        const amrex::Real face_x = m_face_flux_diag.face_x;
        const amrex::Real lx = probhi[0] - problo[0];
        const bool periodic_x = geom.isPeriodic(0);
        const bool periodic_y = geom.isPeriodic(1);
        const amrex::Real face_area = AMREX_D_TERM(amrex::Real(1.0), * dx[1], * dx[2]);
        const auto dxi = geom.InvCellSizeArray();
        const auto is_periodic = geom.isPeriodicArray();

        amrex::Gpu::DeviceVector<amrex::Real> flux_bins_d(ny, amrex::Real(0.0));
        amrex::Real* flux_bins_ptr = flux_bins_d.dataPtr();

        for (typename StochasticPC::ParIterType pti(*stochastic_particles, lev); pti.isValid(); ++pti) {
            auto& ptile = stochastic_particles->ParticlesAt(lev, pti);
            auto& aos = ptile.GetArrayOfStructs();
            const int np = aos.numParticles();
            auto* pstruct = aos().data();

            amrex::ParallelFor(np, [=] AMREX_GPU_DEVICE (int i) noexcept
            {
                auto const& p = pstruct[i];
                amrex::Real xold = p.rdata(RealIdx::xold);
                amrex::Real yold = p.rdata(RealIdx::yold);
                amrex::Real xnew = p.pos(0);
                auto new_pos = getNewCell(p, problo, dxi, domain);
                amrex::ignore_unused(new_pos, dxi, is_periodic);

                amrex::Real disp = xnew - xold;
                if (periodic_x) {
                    if (disp > amrex::Real(0.5) * lx) {
                        disp -= lx;
                    } else if (disp < -amrex::Real(0.5) * lx) {
                        disp += lx;
                    }
                }

                amrex::Real xnew_unwrapped = xold + disp;
                amrex::Real sign = amrex::Real(0.0);
                auto crosses_face = [=] AMREX_GPU_DEVICE (amrex::Real face_loc) noexcept
                {
                    if (disp > amrex::Real(0.0)) {
                        return (xold < face_loc && xnew_unwrapped >= face_loc) ? amrex::Real(-1.0)
                                                                               : amrex::Real(0.0);
                    } else if (disp < amrex::Real(0.0)) {
                        return (xold >= face_loc && xnew_unwrapped < face_loc) ? amrex::Real(1.0)
                                                                                : amrex::Real(0.0);
                    }
                    return amrex::Real(0.0);
                };

                sign = crosses_face(face_x);
                if (periodic_x && sign == amrex::Real(0.0)) {
                    sign = crosses_face(face_x + lx);
                }
                if (periodic_x && sign == amrex::Real(0.0)) {
                    sign = crosses_face(face_x - lx);
                }

                if (sign == amrex::Real(0.0)) {
                    return;
                }

                if (periodic_y) {
                    amrex::Real ly = probhi[1] - problo[1];
                    if (yold < problo[1]) {
                        yold += ly;
                    } else if (yold >= probhi[1]) {
                        yold -= ly;
                    }
                }

                int j = static_cast<int>(amrex::Math::floor((yold - problo[1]) / dx[1]));
                j = amrex::max(0, amrex::min(ny - 1, j));
                amrex::Gpu::Atomic::AddNoRet(&flux_bins_ptr[j], sign / (dt_lev * face_area));
            });
        }

        amrex::Gpu::streamSynchronize();
        amrex::Gpu::copy(amrex::Gpu::deviceToHost,
                         flux_bins_d.begin(), flux_bins_d.end(),
                         m_particle_face_flux_profile.begin());
        amrex::ParallelDescriptor::ReduceRealSum(m_particle_face_flux_profile.data(), ny);
    }

    [[nodiscard]] bool UsingParticles() const
    {
        return use_particles != 0;
    }

    // Faces flagged as walls (first-order extrapolation, zero flux) reflect the particles; the other non-periodic
    // faces (ext_dir, empty reservoir) absorb them
    void SetWallBoundaries (amrex::BCRec const& bc)
    {
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            m_wall_lo[d] = (bc.lo(d) == amrex::BCType::foextrap) ? 1 : 0;
            m_wall_hi[d] = (bc.hi(d) == amrex::BCType::foextrap) ? 1 : 0;
        }
    }

    // Cells a particle leaves along one direction on its way from cell iold (position xold) to the unreflected
    // position xnew: leg 1 from a1 towards b1 (b1 excluded), then leg 2 from a2 towards b2 after a reflection at a
    // wall face. As in the image wall of the cell model, the departure through the wall face is counted and comes
    // back into the edge cell. A periodic move is unwrapped; leaving through a non-wall face of a non-periodic
    // domain ends the path one cell outside.
    // All position arithmetic is in particle precision (amrex::ParticleReal) with the same cell index as AMReX's
    // binning (getParticleCell: floor((x - plo)*dxi)); with PRECISION=FLOAT, rounding the double position to float
    // put particles just below a face into the upper cell and lost their departure. A periodic move is unwrapped
    // on the index (cell of the wrapped position -/+ ncell), not on the position, so it is exact as well.
    struct DeparturePath { int a1, b1, a2, b2; };

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static DeparturePath DeparturePathOf (int iold, amrex::ParticleReal xold, amrex::ParticleReal xnew,
                                          amrex::ParticleReal problo, amrex::ParticleReal probhi,
                                          amrex::ParticleReal dxi, bool periodic, bool wall_lo,
                                          bool wall_hi, int dom_lo, int dom_hi) noexcept
    {
        auto index = [=] (amrex::ParticleReal y) noexcept
        {
            const int i = static_cast<int>(amrex::Math::floor((y - problo)*dxi)) + dom_lo;
            return periodic ? i : amrex::max(dom_lo-1, amrex::min(dom_hi+1, i));
        };
        if (periodic) {
            const amrex::ParticleReal len = probhi - problo;
            const amrex::ParticleReal disp = xnew - xold;
            const int ncell = dom_hi - dom_lo + 1;
            int inew = index(xnew);
            if (disp > amrex::ParticleReal(0.5)*len) {
                inew -= ncell;
            } else if (disp < -amrex::ParticleReal(0.5)*len) {
                inew += ncell;
            }
            return {iold, inew, inew, inew};
        }
        const amrex::ParticleReal x = xnew;
        if (wall_lo && x < problo) {
            return {iold, dom_lo-1, dom_lo, index(ReflectAtWallFaces(x, problo, probhi, wall_lo, wall_hi))};
        }
        if (wall_hi && x > probhi) {
            return {iold, dom_hi+1, dom_hi, index(ReflectAtWallFaces(x, problo, probhi, wall_lo, wall_hi))};
        }
        const int inew = index(x);
        return {iold, inew, inew, inew};
    }

    // Departures of this step from each cell along direction adir: pdep comp 0 = particles that left the cell
    // through its low face, comp 1 = through its high face, counted along the path of DeparturePathOf. A hop over
    // several cells (a large drift from an external potential) gives a departure from each cell passed, so the
    // face flux D_R(i-1) - D_L(i) is the signed number of crossings. Call after AdvectWithRandomWalk and before
    // ReflectAtWalls and Redistribute; pdep is (re)defined on the particle grids of lev.
    void AccumulateParticleDepartures (int lev, int adir, amrex::MultiFab& pdep)
    {
        if (!stochastic_particles) {
            return;
        }
        const amrex::BoxArray& pba = stochastic_particles->ParticleBoxArray(lev);
        const amrex::DistributionMapping& pdm = stochastic_particles->ParticleDistributionMap(lev);
        if (pdep.nComp() != 2 || pdep.boxArray() != pba || pdep.DistributionMap() != pdm) {
            pdep.define(pba, pdm, 2, 0);
        }

        const amrex::Geometry& geom = stochastic_particles->Geom(lev);
        const auto problo = geom.ProbLoArray();
        const auto probhi = geom.ProbHiArray();
        const auto dxi = geom.InvCellSizeArray();
        const amrex::Box domain = geom.Domain();
        const bool periodic = geom.isPeriodic(adir);
        const bool wall_lo = m_wall_lo[adir] != 0;
        const bool wall_hi = m_wall_hi[adir] != 0;
        const int old_idx = RealIdx::xold + adir;
        const int dom_lo = domain.smallEnd(adir);
        const int dom_hi = domain.bigEnd(adir);

        // farthest cell from the origin on any path sets the ghost width of the accumulator
        amrex::Gpu::DeviceScalar<int> hop_d(0);
        int* hop_ptr = hop_d.dataPtr();
        for (typename StochasticPC::ParIterType pti(*stochastic_particles, lev); pti.isValid(); ++pti) {
            auto* pstruct = stochastic_particles->ParticlesAt(lev, pti).GetArrayOfStructs()().data();
            const int np = pti.numParticles();
            amrex::ParallelFor(np, [=] AMREX_GPU_DEVICE (int i) noexcept
            {
                auto const& p = pstruct[i];
                const int iold = getOldCell(p, problo, dxi, domain)[adir];
                const DeparturePath path = DeparturePathOf(iold, p.rdata(old_idx), p.pos(adir), problo[adir],
                                                           probhi[adir], dxi[adir], periodic, wall_lo, wall_hi,
                                                           dom_lo, dom_hi);
                const int hop = amrex::max(amrex::Math::abs(path.b1 - iold),
                                           amrex::max(amrex::Math::abs(path.a2 - iold),
                                                      amrex::Math::abs(path.b2 - iold)));
                amrex::Gpu::Atomic::Max(hop_ptr, hop);
            });
        }
        int max_hop = hop_d.dataValue();
        amrex::ParallelDescriptor::ReduceIntMax(max_hop);
        amrex::IntVect ng(0);
        ng[adir] = amrex::min(max_hop, domain.length(adir));

        amrex::MultiFab acc(pba, pdm, 2, ng);
        acc.setVal(amrex::Real(0.0));
        for (typename StochasticPC::ParIterType pti(*stochastic_particles, lev); pti.isValid(); ++pti) {
            auto* pstruct = stochastic_particles->ParticlesAt(lev, pti).GetArrayOfStructs()().data();
            const int np = pti.numParticles();
            auto const& dep = acc.array(pti);

            amrex::ParallelFor(np, [=] AMREX_GPU_DEVICE (int i) noexcept
            {
                auto const& p = pstruct[i];
                amrex::IntVect iv = getOldCell(p, problo, dxi, domain);
                const DeparturePath path = DeparturePathOf(iv[adir], p.rdata(old_idx), p.pos(adir), problo[adir],
                                                           probhi[adir], dxi[adir], periodic, wall_lo, wall_hi,
                                                           dom_lo, dom_hi);
                for (int leg = 0; leg < 2; ++leg) {
                    const int a = (leg == 0) ? path.a1 : path.a2;
                    const int b = (leg == 0) ? path.b1 : path.b2;
                    const int step = (b < a) ? -1 : 1;
                    const int comp = (b < a) ? 0 : 1;
                    for (int c = a; c != b; c += step) {
                        iv[adir] = c;
                        amrex::Gpu::Atomic::AddNoRet(&dep(iv, comp), amrex::Real(1.0));
                    }
                }
            });
        }
        acc.SumBoundary(geom.periodicity());
        amrex::MultiFab::Copy(pdep, acc, 0, 0, 2, 0);
    }

    [[nodiscard]] amrex::Vector<amrex::Real> const& GetFaceFluxDiagnosticsProfile() const
    {
        return m_particle_face_flux_profile;
    }

    void advance_particles(int lev, amrex::Real time, amrex::Real dt_lev, amrex::Real cell_vol,
                           amrex::MultiFab& phi_crse_old,
                           amrex::MultiFab& phi_crse_new,
                           amrex::MultiFab& phi_fine)
    {
        // Update stochastic particles
        if (use_particles && multilevel_run) {
            AMREX_ALWAYS_ASSERT(lev == 1);
            const amrex::Geometry& geom_fine = stochastic_particles->GetParGDB()->Geom(lev);

            // **********************************************************************
            // Fill a temporary phi_grown with phi from "coarse" level
            // **********************************************************************
            // amrex::Print() << "PARTICLE BOXARRAY " << stochastic_particles->ParticleBoxArray(0) << std::endl;
            // amrex::Print() << "PARTICLE BOXARRAY " << stochastic_particles->ParticleBoxArray(1) << std::endl;
            amrex::MultiFab phi_grown(stochastic_particles->ParticleBoxArray(1),
                                      stochastic_particles->ParticleDistributionMap(1),1,0);
            phi_crse_old.FillBoundary(geom_fine.periodicity());
            phi_grown.ParallelCopy(phi_crse_old,0,0,1,1,0,geom_fine.periodicity());

            // **********************************************************************
            // Create new particles in first layer of ghost cells around the level 1 grids
            // **********************************************************************
            amrex::BoxArray ba_to_exclude(phi_fine.boxArray());

            amrex::Print() << "Adding particles in advance " << std::endl;

            amrex::Real factor = m_factor;
            stochastic_particles->AddParticles(phi_grown, ba_to_exclude, factor,
                                               m_external_potential, m_ensemble_dir, time);

            // **********************************************************************
            // Advect the particles in the valid region and in the ghost region
            // **********************************************************************
            BeginFaceFluxDiagnostics(lev, dt_lev);
            stochastic_particles->AdvectWithRandomWalk(lev, dt_lev, time,
                                        m_external_potential, m_ensemble_dir);
            stochastic_particles->ReflectAtWalls(lev, m_wall_lo, m_wall_hi);
            EndFaceFluxDiagnostics(lev, dt_lev);

            // **********************************************************************
            // Account for particles that went from crse --> fine BEFORE Redistribute
            // **********************************************************************
            amrex::MultiFab phi_grown2(phi_grown.boxArray(),phi_grown.DistributionMap(),1,1);
            phi_grown2.setVal(amrex::Real(0.));

            stochastic_particles->RefluxCrseToFine(phi_fine.boxArray(), phi_grown2);

            phi_grown2.mult(1./cell_vol,0,1,1);

            phi_crse_new.ParallelAdd(phi_grown2, 0, 0, 1, amrex::IntVect::TheUnitVector(),
                                     amrex::IntVect::TheUnitVector());

            // **********************************************************************
            // Put particles on the correct levels and in the right boxes
            // **********************************************************************
            stochastic_particles->Redistribute();

            // **********************************************************************
            // Remove particles on the coarsest level
            // **********************************************************************

            //amrex::Print() << "Before Removal we have  " << stochastic_particles->TotalNumberOfParticles() <<
            //                  " stochastic particles." << std::endl;

            int crse_lev = 0;
            stochastic_particles->RemoveParticlesAtLevel(crse_lev);

            //amrex::Print() << " After Removal we have  " << stochastic_particles->TotalNumberOfParticles() <<
            //                  " stochastic particles." << std::endl;

            // **********************************************************************
            // Account for particles that went from fine --> crse
            // **********************************************************************

            phi_grown.setVal(amrex::Real(0.));

            stochastic_particles->RefluxFineToCrse(phi_fine.boxArray(), phi_grown);

            phi_grown.mult(1./cell_vol);
#if (AMREX_SPACEDIM == 2)
            print_state(phi_grown, amrex::IntVect(31,16));
#else
            print_state(phi_grown, amrex::IntVect(31,16,0));
#endif

            phi_crse_new.ParallelAdd(phi_grown,0,0,1);

            // **********************************************************************
            // Remove particles that are not in the valid boxArray used by phi_fine
            // **********************************************************************
            stochastic_particles->RemoveParticlesNotInBA(phi_fine.boxArray());

            // **********************************************************************
            // Define phi at level 1 from the particle count
            // **********************************************************************
            phi_grown.setVal(amrex::Real(0.));
            stochastic_particles->Increment(phi_grown, lev);

            // *****************************************************************************
            // Overwrite phi at level 0 from phi at level 1 only in the valid level 1 region
            // *****************************************************************************
            phi_fine.ParallelCopy(phi_grown,0,0,1);

            phi_fine.mult(1./cell_vol);
            amrex::Print() << "Used the particle locations to define phi at level 1 " << std::endl;
        }
    }

    void advance_particles(int lev, amrex::Real time, amrex::Real dt_lev, amrex::Real cell_vol,
                           amrex::MultiFab& phi_crse_new, int a_istep,
                           amrex::MultiFab* pdep = nullptr, int pdep_dir = 0)
    {
        // The component of phi_crse_new that will be modified based on Particles
        const int comp_id = 1;
        // Update stochastic particles
        if (use_particles && (multilevel_run == 0)) {
            //***********************************************************************
            // Delete particles and re-add them to remove history effects
            //***********************************************************************
            if (m_remove_particle_history &&
                (a_istep % m_remove_hist_freq == 0)) {
                // Store phi based on current particle location
                amrex::MultiFab phi_crse_old(phi_crse_new.boxArray(),
                                             phi_crse_new.DistributionMap(),
                                             1, phi_crse_new.nGrow());
                phi_crse_old.setVal(amrex::Real(0.));
                stochastic_particles->Increment(phi_crse_old, lev);
                phi_crse_old.FillBoundary(
                        stochastic_particles->GetParGDB()->Geom(lev).periodicity());
                phi_crse_old.mult(1./cell_vol);
                // Delete the current state of ALL particles
                stochastic_particles->RemoveParticlesAtLevel(lev);
                // Add them again based on phi_crse_old
                stochastic_particles->InitParticles(phi_crse_old, m_external_potential,
                                                    m_ensemble_dir, time, lev);
                // **********************************************************************
                // Redistribute so every particle is in the "correct" place
                // **********************************************************************
                stochastic_particles->Redistribute();
                // **********************************************************************
                // Remove particles that are not in the valid boxArray
                // **********************************************************************
                stochastic_particles->RemoveParticlesNotInBA(phi_crse_old.boxArray(), lev);
            }

            // **********************************************************************
            // Advect the particles in the valid region and in the ghost region
            // **********************************************************************
            BeginFaceFluxDiagnostics(lev, dt_lev);
            stochastic_particles->AdvectWithRandomWalk(lev, dt_lev, time,
                                        m_external_potential, m_ensemble_dir);
            if (pdep != nullptr) {
                AccumulateParticleDepartures(lev, pdep_dir, *pdep);
            }
            stochastic_particles->ReflectAtWalls(lev, m_wall_lo, m_wall_hi);
            EndFaceFluxDiagnostics(lev, dt_lev);
            // **********************************************************************
            // Put particles on the correct levels and in the right boxes
            // **********************************************************************
            stochastic_particles->Redistribute();
            // **********************************************************************
            // Remove particles that are not in the valid boxArray
            // **********************************************************************
            stochastic_particles->RemoveParticlesNotInBA(phi_crse_new.boxArray(), lev);
            // **********************************************************************
            // Define comp_id = 1 of phi_crse_new based on particles
            // **********************************************************************
            amrex::MultiFab phi_from_ptcls(phi_crse_new, amrex::make_alias, comp_id, 1);
            phi_from_ptcls.setVal(amrex::Real(0.));
            stochastic_particles->Increment(phi_from_ptcls, lev);
            phi_from_ptcls.FillBoundary(
                    stochastic_particles->GetParGDB()->Geom(lev).periodicity());
            phi_from_ptcls.mult(1./cell_vol);
        }
    }

    void Redistribute()
    {
        if (use_particles) {
            stochastic_particles->Redistribute();
        }
    }

    std::string pp_prefix {"amr"};

    int use_particles;
    int multilevel_run;
    std::unique_ptr<StochasticPC> stochastic_particles;
    amrex::Vector<std::string> particle_varnames = {"xold", "yold", "zold"};
    // This variable decides if a particular direction is ensemble direction
    // grid spacing along ensemble directions needs to be UNITY
    amrex::Vector<int> m_ensemble_dir = {AMREX_D_DECL(0, 0, 0)};
    // This bool controls if the positions of particles are
    // reinitialized after every time step. ONLY used in ensemble mode
    bool m_remove_particle_history = false;
    int m_remove_hist_freq = 1;
    ExternalPotential m_external_potential;
    amrex::Real m_factor = amrex::Real(0.9);
    FaceFluxDiagnosticsConfig m_face_flux_diag;
    amrex::Vector<amrex::Real> m_particle_face_flux_profile;
    amrex::GpuArray<int, AMREX_SPACEDIM> m_wall_lo{AMREX_D_DECL(0, 0, 0)};
    amrex::GpuArray<int, AMREX_SPACEDIM> m_wall_hi{AMREX_D_DECL(0, 0, 0)};
};
#endif
