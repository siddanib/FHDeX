#ifndef STOCHASTIC_PC_H_
#define STOCHASTIC_PC_H_

#include <AMReX_Math.H>
#include <AMReX_Particles.H>
#include <AMReX_ParmParse.H>

#include <ExternalPotential.H>

struct RealIdx
{
    enum {
        xold = 0,
        yold, zold,
        ncomps
    };
};

struct IntIdx
{
    enum {
        ncomps = 0
    };
};

/*

  Helper function that converts global 3D index to *local* id index
  in a given box.

 */
struct FlatIndex {
    amrex::Dim3 lo;
    amrex::Dim3 hi;
    FlatIndex (amrex::Box bx)
        : lo(amrex::lbound(bx)), hi(amrex::ubound(bx)) {}

    AMREX_GPU_HOST_DEVICE
    unsigned int operator() (int i, int j, int k) const {
        int ix = i - lo.x;
        int iy = j - lo.y;
        int iz = k - lo.z;
        int nx = hi.x-lo.x+1;
        int ny = hi.y-lo.y+1;
        int nz = hi.z-lo.z+1;
        unsigned int uix = amrex::min(nx-1,amrex::max(0,ix));
        unsigned int uiy = amrex::min(ny-1,amrex::max(0,iy));
        unsigned int uiz = amrex::min(nz-1,amrex::max(0,iz));
        unsigned int cellid = (uix * ny + uiy) * nz + uiz;
        return cellid;
    }
};

class StochasticPC
    : public amrex::ParticleContainer<RealIdx::ncomps, IntIdx::ncomps, 0, 0,
                                      amrex::DefaultAllocator>
{

public:

    StochasticPC (amrex::ParGDBBase* gdb)
        : amrex::ParticleContainer<RealIdx::ncomps, IntIdx::ncomps, 0, 0,
                                   amrex::DefaultAllocator>(gdb)
        {
            amrex::ParmParse pp;
            pp.query("stochastic_particle_init", m_stochastic_particle_init);
        }

    StochasticPC (const amrex::Geometry            & geom,
                  const amrex::DistributionMapping & dmap,
                  const amrex::BoxArray            & ba)
        : amrex::ParticleContainer<RealIdx::ncomps, IntIdx::ncomps, 0, 0,
                                   amrex::DefaultAllocator>(geom, dmap, ba)
        {
            amrex::ParmParse pp;
            pp.query("stochastic_particle_init", m_stochastic_particle_init);
        }

    void InitParticles (amrex::MultiFab& phi_fine,
                        ExternalPotential const& external_potential,
                        amrex::Vector<int> const& ensemble_dir,
                        amrex::Real time,
                        const int lev = 1);
    void AddParticles  (amrex::MultiFab& phi_fine, const amrex::BoxArray& ba_to_exclude,
                        amrex::Real factor,
                        ExternalPotential const& external_potential,
                        amrex::Vector<int> const& ensemble_dir,
                        amrex::Real time,
                        const int lev = 1);

    void ColorParticlesWithPhi (amrex::MultiFab const& phi_fine);

    void AdvectWithRandomWalk (int lev, amrex::Real dt, amrex::Real time,
                               ExternalPotential const& external_potential,
                               amrex::Vector<int>& a_ensemble_dir);

    // mirror the particles that crossed a wall face of a non-periodic direction back into the domain
    void ReflectAtWalls (int lev, amrex::GpuArray<int,AMREX_SPACEDIM> const& wall_lo,
                         amrex::GpuArray<int,AMREX_SPACEDIM> const& wall_hi);

    void RemoveParticlesNotInBA (const amrex::BoxArray& ba_to_keep,
                                 const int lev = 1);
    void RefluxCrseToFine (const amrex::BoxArray& ba_to_keep, amrex::MultiFab& phi_for_reflux);
    void RefluxFineToCrse (const amrex::BoxArray& ba_to_keep, amrex::MultiFab& phi_fine_for_reflux);

protected:
    amrex::ParticleLocator<amrex::DenseBins<amrex::Box> > m_reflux_particle_locator;
    // When false, npart_in_cell = floor(phi*cell_vol) exactly — no stochastic
    // rounding. Useful when phi*cell_vol is already an integer (e.g. piecewise_x).
    bool m_stochastic_particle_init = true;
};

// Mirror a coordinate at the wall faces of [lo, hi], once at each side (a move longer than the domain is not
// folded back completely). In particle precision: amrex::Real may be float (PRECISION=FLOAT) while particle
// positions are double, and rounding a position to float can move it into the neighbouring cell.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::ParticleReal ReflectAtWallFaces (amrex::ParticleReal x, amrex::ParticleReal lo, amrex::ParticleReal hi,
                                        bool wall_lo, bool wall_hi) noexcept
{
    if (wall_lo && x < lo) { x = amrex::ParticleReal(2.0)*lo - x; }
    if (wall_hi && x > hi) { x = amrex::ParticleReal(2.0)*hi - x; }
    return x;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::IntVect getNewCell (StochasticPC::ParticleType const& p,
                           amrex::GpuArray<amrex::Real,AMREX_SPACEDIM> const& plo,
                           amrex::GpuArray<amrex::Real,AMREX_SPACEDIM> const& dxi,
                           const amrex::Box& domain) noexcept
{
    return getParticleCell(p, plo, dxi, domain);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::IntVect getOldCell (StochasticPC::ParticleType const& p,
                           amrex::GpuArray<amrex::Real,AMREX_SPACEDIM> const& plo,
                           amrex::GpuArray<amrex::Real,AMREX_SPACEDIM> const& dxi,
                           const amrex::Box& domain) noexcept
{
    amrex::IntVect iv(
        AMREX_D_DECL(int(amrex::Math::floor((p.rdata(RealIdx::xold)-plo[0])*dxi[0])),
                     int(amrex::Math::floor((p.rdata(RealIdx::yold)-plo[1])*dxi[1])),
                     int(amrex::Math::floor((p.rdata(RealIdx::zold)-plo[2])*dxi[2]))));
    iv += domain.smallEnd();
    return iv;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::IntVect periodicCorrectOldCell (const amrex::IntVect& old_pos,
                                       const amrex::IntVect& new_pos,
                                       const amrex::GpuArray<int,AMREX_SPACEDIM>& is_periodic,
                                       const amrex::Box& domain) noexcept
{
    amrex::IntVect shifted = old_pos;
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim)
    {
        if (!is_periodic[idim]) { continue; }
        if (amrex::Real(new_pos[idim] - old_pos[idim]) > 0.5*amrex::Real(domain.length(idim))) {
            shifted[idim] += domain.length(idim);
            continue;
        }
        if (amrex::Real(new_pos[idim] - old_pos[idim]) < -0.5*amrex::Real(domain.length(idim))) {
            shifted[idim] -= domain.length(idim);
            continue;
        }
    }
    return shifted;
}
#endif
