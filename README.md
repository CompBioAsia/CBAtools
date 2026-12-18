# CBA-Tools
A package providing useful tools for Amber-focussed MD simulation setup.

Updated for CompBioAsia 2027.

Assuming that you have the **Ambertools** package already installed (e.g. from conda), then installing the package makes available a couple of command-line utilities:

### yaspt

Provides a workflow that calls programs from **Ambertools** to complete all steps required to parameterize a biomolecular system, starting from a PDB format file of the solute.
```
usage: yaspt [-h] [-y YAML_FILE] [-v] [-t]

YASPT - Yet Another Simulation Preparation Tool

options:
  -h, --help            show this help message and exit
  -y, --yaml YAML_FILE  Input YAML file with system preparation parameters
  -v, --version         show program's version number and exit
  -t, --template        Output a template YAML file

```
#### Example (from test folder):
```
% yaspt -y abl_ligand.yml 
Checking input yaml file abl_ligand.yml:
  Warning: No value for parameter protein_ff provided, setting to default of ff14SB.
  Warning: No value for parameter ligand_ff provided, setting to default of gaff.
  Warning: No value for parameter target_pH provided, setting to default of 7.4.
  Warning: No value for parameter water_model provided, setting to default of TIP3P.
  Warning: No value for parameter target_ion_molarity provided, setting to default of 0.15.
  Warning: No value for parameter salt provided, setting to default of NaCl.
  Warning: No value for parameter padding provided, setting to default of 12.0.
  Validated YAML file written to abl_ligand/abl_ligand.yml

Checking source file abl_ligand_model_0.pdb using pdb4amber:
  No issues

Preparing protein structure using pdb2pqr and propka:
  Modified amino acid residue names:
    HIS14A -> HID14A
    HIS63A -> HID63A
    HIS129A -> HID129A
    HIS143A -> HID143A
    HIS164A -> HID164A
    HIS258A -> HID258A
  Leap-ready PDB file written to abl_ligand/abl_ligand.pdb

Preparing non-standard residues using antechamber and parmchk2:
  Note: Parameterization penalty for LIG: 1338.0
  Created mol2 file abl_ligand/LIG_gaff.mol2
  Created frcmod file abl_ligand/LIG_gaff.frcmod

Generating coordinate and topology files using tleap:
  Created restart file abl_ligand/abl_ligand.rst7
  Created topology file abl_ligand/abl_ligand.prmtop
  Saved leap input file as abl_ligand/abl_ligand_tleap.in
  Saved leap log file as abl_ligand/abl_ligand_tleap.log

```
#### A note about partial charge calculations

By default, *antechamber* performs a QM-level structure optimisation before calculating atomic partial charges, however the optimised coordinates are never used. A test on 620 small molecules with between 10-40 heavy atoms, taken from the
PDB Chemical Components Dictionary, shows that if *antechamber* is run with the option to skip the geometry
optimisation, the resulting partial charges differ only very slightly (MAE 0.011), and by even less (MAE0.009) if molecules including atoms with calculated partial charges >= 1.0 are excluded, and the time-saving can be considerable (c 100x
faster for a 30 heavy-atom molecule).

**YASPT** therefore includes a *qm_opt* option. If set to 'on' then the default antechamber process (with full QM optimisation) is run. If set to 'off' then antechamber is run withut QM optimisation. If set to 'auto' (the default), then the
fast option is tried first, but then if any partial charge if found to be >= 1.0, it is re-run with optimisation turned on.

--------------------

### mesmy

Generates the script and input files to run a multi-step MD equilibration workflow, using a protocol adapted from one developed originally by the [Hughes group at the University of Montana](https://www.umt.edu/people/Hughes4623).

```
usage: mesmy [-h] -i INPCRD -p PRMTOP [--version]

Create a script for a multi-step Amber MD relaxation/equilibration workflow.

options:
  -h, --help           show this help message and exit
  -i, --inpcrd INPCRD  Input Amber CRD file.
  -p, --prmtop PRMTOP  Input Amber PRMTOP file.
  --version            show program's version number and exit

```


## Authors

* Charlie Laughton charles.laughton@nottingham.ac.uk
* Bindu Kolli hima-bindu.kolli@stfc.ac.uk
