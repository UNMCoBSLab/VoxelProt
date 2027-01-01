"""Write predicted atoms in their original residue and chain groups."""

from collections import defaultdict

from Bio.PDB import Chain, Model, PDBIO, Residue, Structure


def atoms_to_pdb(atom_list, out_fn):
    groups = defaultdict(list)
    for atom in atom_list:
        res = atom.get_parent()
        chain_id = res.get_parent().id
        hetfield, resseq, icode = res.get_id()
        key = (chain_id, (hetfield, resseq, icode), res.get_resname())
        groups[key].append(atom)

    # a new Structure object
    struct = Structure.Structure("X")
    model = Model.Model(0)
    struct.add(model)

    # Chain > Residue > Atoms
    for (chain_id, res_id, resname), atoms in groups.items():
        if not model.has_id(chain_id):
            chain = Chain.Chain(chain_id)
            model.add(chain)
        else:
            chain = model[chain_id]

        # add residue
        residue = Residue.Residue(res_id, resname, segid="")
        chain.add(residue)

        # add the atoms
        for atom in atoms:
            residue.add(atom)

    io = PDBIO()
    io.set_structure(struct)
    io.save(out_fn)
