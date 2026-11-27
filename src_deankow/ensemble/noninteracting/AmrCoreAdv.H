#ifndef AmrCoreAdv_H_
#define AmrCoreAdv_H_

#include <AMReX_Config.H>
#ifdef AMREX_PARTICLES
#   include "ParticleData.H"
#endif

#include <AMReX_AmrCore.H>
#include <AMReX_BCRec.H>
#include <AMReX_Enum.H>
#include <AMReX_FluxRegister.H>
#include <AMReX_FillPatcher.H>
#include <AMReX_Vector.H>

#include <ExternalPotential.H>
#include <FluxMode.H>
#include <torch/script.h>

#include <limits>
#include <memory>
#include <string>

AMREX_ENUM(InitType,
    uniform,
    piecewise_x,
    external_potential_x
);

class IntermediateScatteringFunction;
class StructureFactorAnalysis;

class AmrCoreAdv
    : public amrex::AmrCore
{
public:

    ////////////////
    // public member functions

    // constructor - reads in parameters from inputs file
    //             - sizes multilevel arrays and data structures
    AmrCoreAdv ();
    ~AmrCoreAdv () override;

    AmrCoreAdv (AmrCoreAdv&& rhs) noexcept;
    AmrCoreAdv& operator= (AmrCoreAdv&& rhs) noexcept;

    AmrCoreAdv (const AmrCoreAdv& rhs) = delete;
    AmrCoreAdv& operator= (const AmrCoreAdv& rhs) = delete;

    // advance solution to final time
    void Evolve ();

    // initializes multilevel data
    void InitData ();

    // Create the special boxArray that handles the particle-mesh communication
    void MakeFBA (const amrex::BoxArray& ba);

    // Make a new level using provided BoxArray and DistributionMapping and
    // fill with interpolated coarse level data.
    // overrides the pure virtual function in AmrCore
    void MakeNewLevelFromCoarse (int lev, amrex::Real time, const amrex::BoxArray& ba,
                                 const amrex::DistributionMapping& dm) override;

    // Remake an existing level using provided BoxArray and DistributionMapping and
    // fill with existing fine and coarse data.
    // overrides the pure virtual function in AmrCore
    void RemakeLevel (int lev, amrex::Real time, const amrex::BoxArray& ba,
                      const amrex::DistributionMapping& dm) override;

    // Delete level data
    // overrides the pure virtual function in AmrCore
    void ClearLevel (int lev) override;

    // Make a new level from scratch using provided BoxArray and DistributionMapping.
    // Only used during initialization.
    // overrides the pure virtual function in AmrCore
    void MakeNewLevelFromScratch (int lev, amrex::Real time, const amrex::BoxArray& ba,
                                  const amrex::DistributionMapping& dm) override;

    // tag all cells for refinement
    // overrides the pure virtual function in AmrCore
    void ErrorEst (int lev, amrex::TagBoxArray& tags, amrex::Real time, int ngrow) override;

    // Advance phi at a single level for a single time step, update flux registers
    void AdvancePhiAtLevel (int lev, amrex::Real time, amrex::Real dt_lev, int iteration, int ncycle);

    // compute dt from CFL considerations
    amrex::Real EstTimeStep (int lev, amrex::Real time);

#ifdef AMREX_PARTICLES
    ParticleData particleData;
#endif


private:

    ////////////////
    // private member functions

    // read in some parameters from inputs file
    void ReadParameters( amrex::Vector<int>& bc_lo, amrex::Vector<int>& bc_hi);

    // set covered coarse cells to be the average of overlying fine cells
    void AverageDown ();

    // more flexible version of AverageDown() that lets you average down across multiple levels
    void AverageDownTo (int crse_lev);

    enum class FillPatchType { fillpatch_class, fillpatch_function };

    // compute a new multifab by coping in phi from valid region and filling ghost cells
    // works for single level and 2-level cases (fill fine grid ghost by interpolating from coarse)
    void FillPatch (int lev, amrex::Real time, amrex::MultiFab& mf, int icomp,
                    int ncomp, FillPatchType fptype);

    // fill an entire multifab by interpolating from the coarser level
    // this comes into play when a new level of refinement appears
    void FillCoarsePatch (int lev, amrex::Real time, amrex::MultiFab& mf, int icomp, int ncomp);

    // Pack pointers to phi_old and/or phi_new and associated times.
    void GetData (int lev, amrex::Real time, amrex::Vector<amrex::MultiFab*>& data,
                  amrex::Vector<amrex::Real>& datatime);

    // Advance a level by dt - includes a recursive call for finer levels
    void timeStepWithSubcycling (int lev, amrex::Real time, int iteration);

    // Advance all levels by the same dt
    void timeStepNoSubcycling (amrex::Real time, int iteration);

    // a wrapper for EstTimeStep
    void ComputeDt ();

    // write plotfile to disk
    void WritePlotFile () const;

    // write checkpoint file to disk
    void WriteCheckpointFile () const;

    // read checkpoint file from disk
    void ReadCheckpointFile ();

    void InitMLHistoryLevel (int lev, const amrex::BoxArray& ba,
                             const amrex::DistributionMapping& dm);
    void UpdateMLPhiHistory (int lev);
    void UpdateMLCellDepHistory (int lev, const amrex::MultiFab& dep_new);
    void ValidateInitializationParameters () const;
    void InitDiagnostics ();
    void ValidateDiagnosticsMode () const;
    void ConfigureParticleDiagnostics ();
public:
    void InitializeExternalPotentialXLevel0 (amrex::MultiFab& phi, amrex::Real time);
    void CaptureSPDEFaceFluxProfile (int lev, amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> const& fluxes);
    // public: it launches a device lambda (not allowed in private member functions)
    void CaptureSPDEFaceFluxes (int lev, amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> const& fluxes);
    void ComputeReducedDensities (int lev);
private:
    void WriteStepDiagnostics (int lev, amrex::Real time);
    [[nodiscard]] int MapPhysicalXToFaceIndex (amrex::Geometry const& geom, amrex::Real x) const;

    ////////////////
    // private data members

    amrex::Vector<int> istep;      // which step?
    amrex::Vector<int> nsubsteps;  // how many substeps on each level?

    // keep track of old time, new time, and time step at each level
    amrex::Vector<amrex::Real> t_new;
    amrex::Vector<amrex::Real> t_old;
    amrex::Vector<amrex::Real> dt;

    // array of multifabs to store the solution at each level of refinement
    // after advancing a level we use "swap".
    amrex::Vector<amrex::MultiFab> phi_new;
    amrex::Vector<amrex::MultiFab> phi_old;

    // this is essentially a 2*DIM integer array storing the physical boundary
    // condition types at the lo/hi walls in each direction
    amrex::Vector<amrex::BCRec> bcs;  // 1-component

    // stores fluxes at coarse-fine interface for synchronization
    // this will be sized "nlevs_max+1"
    // NOTE: the flux register associated with flux_reg[lev] is associated
    // with the lev/lev-1 interface (and has grid spacing associated with lev-1)
    // therefore flux_reg[0] and flux_reg[nlevs_max] are never actually
    // used in the reflux operation
    amrex::Vector<std::unique_ptr<amrex::FluxRegister> > flux_reg;

    // This is for fillpatch during timestepping, but not for regridding.
    amrex::Vector<std::unique_ptr<amrex::FillPatcher<amrex::MultiFab>>> fillpatcher;

    ////////////////
    // runtime parameters

    // Specific to this application
    amrex::Real npts_scale;
    int alg_type;

    int seed=0;

    amrex::BoxArray grown_fba;

    //amrex::Vector<int> bc_lo(AMREX_SPACEDIM,0);
    //amrex::Vector<int> bc_hi(AMREX_SPACEDIM,0);

    // This variable decides if a particular direction is ensemble direction
    // grid spacing along ensemble directions needs to be UNITY
    amrex::Vector<int> m_ensemble_dir = {AMREX_D_DECL(0, 0, 0)};
    // This variable is used to modify the diffusion coefficient of SPDE
    amrex::Real m_d_spde = amrex::Real(0.5);
    ExternalPotential m_external_potential;
    InitType m_init_type = InitType::uniform;
    amrex::Vector<amrex::Real> m_init_positions;
    amrex::Vector<amrex::Real> m_init_particles_per_interval;
    amrex::Vector<amrex::Real> m_init_x_range;
    amrex::Real m_init_total_particles = amrex::Real(0.0);

    // ML flux configuration
    FluxMode m_flux_mode = FluxMode::gaussian;
    std::string m_ml_model_file;
    int m_ml_load_batch_size = 1;
    int m_ml_history_len = 10;
    int m_ml_history_ngrow = 1;
    int m_ml_flow_steps = 100;
    amrex::Real m_ml_flow_t0 = amrex::Real(0.0);
    amrex::Real m_ml_flow_t1 = amrex::Real(1.0);
    amrex::Real m_ml_t_df = amrex::Real(4.0);
    amrex::Real m_ml_t_loc = amrex::Real(0.0);
    amrex::Real m_ml_t_scale = amrex::Real(1.0);
    amrex::Real m_ml_input_scale = amrex::Real(51.0);
    amrex::Real m_ml_output_mn_fctr = amrex::Real(0.069);
    amrex::Real m_ml_output_std_fctr = amrex::Real(0.2537);
    bool m_quantize_ml_output = false;
    bool m_ml_init_from_particle_ic = false;
    bool m_ml_use_cuda = false;
    // flux_mode = ml_cell: free one-step crossing probability per particle and face (fixed chart centre)
    amrex::Real m_ml_cell_p0 = amrex::Real(0.0691);
    // flux_mode = ml_cell with an external potential: history crossings are the diffusive part only (false,
    // as in training) or the total diffusion + drift crossings (true)
    bool m_ml_cell_hist_total = false;
    std::unique_ptr<torch::jit::script::Module> m_ml_module;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_phi_hist;
    amrex::Vector<amrex::Array<std::unique_ptr<amrex::MultiFab>, AMREX_SPACEDIM>> m_flux_hist;
    // flux_mode = ml_cell: past departures of each cell through its left / right face in the
    // non-ensemble direction, in particles; component 2*h + side (side 0 = left, 1 = right),
    // oldest first like m_phi_hist; ghost cells give the arrivals from the neighbours
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_dep_hist;
    amrex::Vector<int> m_ml_hist_count;
    // flux_mode = ml (face model) or ml_cell (cell outflow model): a TorchScript model and history buffers
    bool UsesMLModel () const {
        return m_flux_mode == FluxMode::ml || m_flux_mode == FluxMode::ml_cell;
    }

    // plot_departures: the plotfiles also hold the departures of the last step from each cell through its low /
    // high face along the single non-ensemble direction, for the particles (pdep_L, pdep_R) and, with
    // flux_mode = ml_cell, for the cell model (dep_L, dep_R: totals after drift, limiter and rounding).
    // In every flux mode they also hold the SPDE solver's (DK or ML) net face fluxes of the last step,
    // flux_L / flux_R = net number of particles crossing the cell's low / high face in the +direction
    // (redundant on interior faces: flux_R(i) = flux_L(i+1); N_new - N_old = flux_L - flux_R)
    bool m_plot_departures = false;
    amrex::MultiFab m_dep_last;
    amrex::MultiFab m_pdep_last;
    amrex::MultiFab m_flux_last;
    int ActiveDir () const {
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            if (m_ensemble_dir[d] == 0) { return d; }
        }
        return 0;
    }

    // maximum number of steps and stop time
    int max_step = std::numeric_limits<int>::max();
    amrex::Real stop_time = std::numeric_limits<amrex::Real>::max();

    // if >= 0 we restart from a checkpoint
    std::string restart_chkfile;

    // advective cfl number - dt = cfl*dx/umax
    amrex::Real cfl = amrex::Real(0.7);

    // how often each level regrids the higher levels of refinement
    // (after a level advances that many time steps)
    int regrid_int = 2;

    // hyperbolic refluxing as part of multilevel synchronization
    int do_reflux = 1;

    // do we subcycle in time?
    int do_subcycle = 1;

    // plotfile prefix and frequency
    std::string plot_file {"plt"};
    int plot_int = -1;

    // checkpoint prefix and frequency
    std::string chk_file {"chk"};
    int chk_int = -1;

    std::unique_ptr<StructureFactorAnalysis> m_structure_factor;
    std::unique_ptr<IntermediateScatteringFunction> m_intermediate_scattering;

    struct DiagnosticsConfig {
        bool enabled = false;
        amrex::Real flux_x = amrex::Real(0.0);
        amrex::Real x_min = amrex::Real(0.0);
        amrex::Real x_max = amrex::Real(0.0);
        std::string file {"diag.dat"};
        int face_index = -1;
        bool header_written = false;
        amrex::Vector<amrex::Real> spde_face_flux;
        amrex::Vector<amrex::Real> particle_face_flux;
        amrex::Vector<amrex::Real> spde_reduced_density;
        amrex::Vector<amrex::Real> particle_reduced_density;
    };

    DiagnosticsConfig m_diag;
};

#endif
