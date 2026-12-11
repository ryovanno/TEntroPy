**Perturbing residues in MD simulations**

The following workflow can be used to perturb individual residues by adding a harmonic positional constraint to the heavy atoms of a residue of interest. The resulting perturbed trajectory can be directly compared to an unperturbed trajectory starting from the same coordinates. 

The following steps outline the simulation setup:

1. Create a new directory for the perturbed MD simulation. Copy over the restart files (.coor, .vel, and .xsc) for the step from which you'd like to start your perturbed trajectory.

2. Write a PDB with the starting coordinates of the perturbed trajectory.

```   
module load vmd
vmd -dispdev text ../../chk1_apo.psf chk1_apo-00015.coor

set sel [atomselect top "all"]
$sel writepdb chk1_200ns.pdb
```

3. Use the included write_perturbation_restraints.tcl script to generate the constraint reference PDB file.
Specify/change the constraining force constant and the residue of interest before running the script. 
Check the resulting PDB file. The restraining force constant should be in the O column for each heavy atom of the residue of interest. 
   
5. Modify your primary configuration file to turn on the restraint potentials.

```
constraints           on
consRef               chk1_apo_200ns.pdb
consKFile             chk1_apo_200ns-perturb.pdb
consKcol              O
```
