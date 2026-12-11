# Usage: vmd -dispdev text -e write_perturbation_restraints.tcl
set basename chk1_apo_200ns

mol load pdb chk1_apo_200ns.pdb

set allatoms [atomselect top all]
set entropydonor [atomselect top "(segid PROA or segid PROB) and resid 96  and not hydrogen"]

# Empty the position locaiton
$allatoms set x 0
$allatoms set y 0
$allatoms set z 0

# Backbone and Sidechain Constraints
$allatoms set occupancy 0
$entropydonor set occupancy 10
$allatoms writepdb ${basename}-perturb.pdb

exit
