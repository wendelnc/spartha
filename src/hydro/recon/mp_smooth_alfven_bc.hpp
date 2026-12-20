// Smooth Alfvén wave boundary modifications

static TaskStatus sub_mp_bc_2D(std::shared_ptr<MeshData<Real>> &md) {
auto pmb = md->GetBlockData(0)->GetBlockPointer();
IndexRange ib = pmb->cellbounds.GetBoundsI(IndexDomain::entire);
IndexRange jb = pmb->cellbounds.GetBoundsJ(IndexDomain::entire);
IndexRange kb = pmb->cellbounds.GetBoundsK(IndexDomain::entire);

std::vector<parthenon::MetadataFlag> flags_ind({Metadata::Independent});
auto cons_pack = md->PackVariablesAndFluxes(flags_ind);

Real theta = 0.463647609000806;
Real ctheta = std::cos(theta);
Real stheta = std::sin(theta);

Real B0 = 1.0;
Real b1av = B0 * ctheta;
Real b2av = B0 * stheta;

pmb->par_for(
    "sub_mp_bc_2D", 0, cons_pack.GetDim(5) - 1,
    kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
    KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {

        const auto &coords = cons_pack.GetCoords(b);
        auto &cons = cons_pack(b);

        Real old_val = cons(IA3, k, j, i);
        Real new_val =
            old_val - (b1av * coords.Xc<2>(j) - b2av * coords.Xc<1>(i));

        cons(IA3, k, j, i) = new_val;
    });

return TaskStatus::complete;
}


static TaskStatus add_mp_bc_2D(std::shared_ptr<MeshData<Real>> &md) {
auto pmb = md->GetBlockData(0)->GetBlockPointer();
IndexRange ib = pmb->cellbounds.GetBoundsI(IndexDomain::entire);
IndexRange jb = pmb->cellbounds.GetBoundsJ(IndexDomain::entire);
IndexRange kb = pmb->cellbounds.GetBoundsK(IndexDomain::entire);

std::vector<parthenon::MetadataFlag> flags_ind({Metadata::Independent});
auto cons_pack = md->PackVariablesAndFluxes(flags_ind);

Real theta = 0.463647609000806;
Real ctheta = std::cos(theta);
Real stheta = std::sin(theta);

Real B0 = 1.0;
Real b1av = B0 * ctheta;
Real b2av = B0 * stheta;

pmb->par_for(
    "add_mp_bc_2D", 0, cons_pack.GetDim(5) - 1,
    kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
    KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {

        const auto &coords = cons_pack.GetCoords(b);
        auto &cons = cons_pack(b);

        Real old_val = cons(IA3, k, j, i);
        Real new_val =
            old_val + (b1av * coords.Xc<2>(j) - b2av * coords.Xc<1>(i));

        cons(IA3, k, j, i) = new_val;
    });

return TaskStatus::complete;
}


static TaskStatus override_mp_bc_2D(std::shared_ptr<MeshData<Real>> &md) {
auto pmb = md->GetBlockData(0)->GetBlockPointer();
IndexRange ib = pmb->cellbounds.GetBoundsI(IndexDomain::entire);
IndexRange jb = pmb->cellbounds.GetBoundsJ(IndexDomain::entire);
IndexRange kb = pmb->cellbounds.GetBoundsK(IndexDomain::entire);

std::vector<parthenon::MetadataFlag> flags_ind({Metadata::Independent});
auto cons_pack = md->PackVariablesAndFluxes(flags_ind);

Real theta = 0.463647609000806;
Real ctheta = std::cos(theta);
Real stheta = std::sin(theta);

Real B0 = 1.0;
Real two_pi = 6.2831853071795864769;

pmb->par_for(
    "override_mp_bc_2D", 0, cons_pack.GetDim(5) - 1,
    kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
    KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {

        const auto &coords = cons_pack.GetCoords(b);
        auto &cons = cons_pack(b);

        Real xtmp =
            coords.Xc<1>(i) * ctheta + coords.Xc<2>(j) * stheta;

        cons(IA3, k, j, i) =
            (0.1 / two_pi) * std::cos(two_pi * xtmp)
            + B0 * coords.Xc<2>(j) * ctheta
            - B0 * coords.Xc<1>(i) * stheta;
    });

return TaskStatus::complete;
}
