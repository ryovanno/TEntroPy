# TEntroPy
a **T**ransfer **Entro**py **Py**thon package for analyzing molecular dynamics simulations

Using this package, you'll be able to construct a directional network based on molecular dynamics simulation trajectories. 

<img width="50%" height="50%" alt="TE_workflow" src="https://github.com/user-attachments/assets/2e5be816-1bf0-4f41-bd96-f6faaae0bb7a" />

To run this pipeline on example data for checkpoint kinase 1 (Chk1), see the tutorial notebook (te_workflow_tutorial.ipynb), or adapt the pipeline for your own simulation data.  

### Installation:

To install TEntroPy, clone this repository and add the src/ directory to your path
`sys.path.append('src')`

Then, import the package

`import TEntroPy as te`

Visualizations involving directed edges require cgo_arrow.py 
https://pymolwiki.org/Cgo_arrow 
