#Library dependencies
import math
import numpy as np
import itertools
import random
import networkx as nx
import sys
from numba import njit
from IPython.display import clear_output
import warnings
import pickle
from MDAnalysis.core.universe import Universe

import dynetan

def convert_residues_to_nodes(source_residues, target_residues, selobj, dnad):
    # Convert residues into nodes using your mapping between nodes and atoms in the protein's PSF.
    source=[] #nodes 
    target=[] #nodes
    for s in source_residues:
        sn=dynetan.toolkit.getNodeFromSel('segid PROA and resid %s'%(s),selobj,dnad.atomToNode)[0]
        source.append(sn)
    for t in target_residues:
        tn=dynetan.toolkit.getNodeFromSel('segid PROA and resid %s'%(t),selobj,dnad.atomToNode)[0]
        target.append(tn)
    return source, target

def get_optimal_paths(nodepairs, G_causal_ave, dnad):
    optimal_paths=[]
    path_directionality=[]

    for pair in nodepairs:
        all_paths_weights=[]
        all_paths_for_nodepair=[]
        unique_paths_for_nodepair=[]
        for w in range(0,dnad.numWinds):
            for path in itertools.islice(nx.shortest_simple_paths(dnad.nxGraphs[w], pair[0], pair[1], weight="dist"), 0, 1): #0 is optimal path 
                if path not in all_paths_for_nodepair:
                    unique_paths_for_nodepair.append(path) #removes duplicate paths across windows to reduce computational cost
                    optimal_paths.append(path)
                all_paths_for_nodepair.append(path)  

        for path_nodes in unique_paths_for_nodepair:
            reverse_path_nodes=list(reversed(path_nodes))

            path_sum_for=0
            for n in range(0,len(path_nodes)):
                if path_nodes[n]!=path_nodes[-1]:
                    #print(G_causal[path_nodes[n]][path_nodes[n+1]][0]['weight'])
                    path_sum_for+=G_causal_ave[path_nodes[n]][path_nodes[n+1]][0]['weight']

            #print(path_sum_for)  

            path_sum_rev=0
            for n in range(0,len(reverse_path_nodes)):
                if reverse_path_nodes[n]!=reverse_path_nodes[-1]:
                    #print(G_causal[reverse_path_nodes[n]][reverse_path_nodes[n+1]][0]['weight'])
                    path_sum_rev+=G_causal_ave[reverse_path_nodes[n]][reverse_path_nodes[n+1]][0]['weight']
    
            #print(path_sum_rev)
            path_directionality.append([path_nodes,abs(path_sum_for-path_sum_rev),path_sum_for,path_sum_rev])

    return path_directionality, optimal_paths

def visualize_directional_paths(path_filename, te_sorted_edges, path_directionality, G_causal, selobj):
    pymolfile=open(path_filename,'w') #Start with a pymol file with create bridge#...
    pymolfile.write('run cgo_arrow.py \n')
    pymolfile.write('set dash_gap, 0\n')
    pymolfile.write('set dash_radius, 0.15\n')
    pymolfile.write('set sphere_scale, 0.6\n')
    pymolfile.write('set cartoon_transparency, 0.2\n')

    colors=['[0.5,0.5,0.5]','[0.741176471, 0.501960784, 0.890196078]','[0.66,0.27,0.13]'] 
    p=0
    for color in colors:
        pymolfile.write('set_color color%s=%s\n'%(str(p),colors[p]))
        p+=1
    bins=[0, 0.1, 0.5, 1.0]

    paircounter=0
    pathcounter=0
    most_directional_paths=sorted(path_directionality,key=lambda t: t[1],reverse=True)
    for path in most_directional_paths:

        resids = [" ".join(dynetan.toolkit.getSelFromNode(n, selobj).split()[-5::]) for n in path[0]]
        
        print("path nodes=%s | path sum diff=%s | forward path sum=%s | reverse path sum=%s"%(resids, path[1],path[2],path[3]))

        c=0
        for node in path[0]:
            #print(dynetan.toolkit.getSelFromNode(node, selobj))     
            if pathcounter==0: #write out top directional path - change index to write more directional paths
                pymolfile.write('show spheres, %s and name CA \n'%dynetan.toolkit.getSelFromNode(node, selobj))
                if node!=path[0][-1]:
                    
                    #print(dynetan.toolkit.getSelFromNode(node, selobj), G_causal[path[0][c]][path[0][c+1]][0]['weight']/te_sorted_edges[0][2].get('weight')) #Weight is scaled by the maximum nTE edge value.
                    
                    binindex=0
                    for b in bins[0:-1]:
                        if float(b)<= G_causal[path[0][c]][path[0][c+1]][0]['weight']/te_sorted_edges[0][2].get('weight') < bins[binindex+1]:
                            idx=bins.index(b)
                            if idx==0:
                                #option1
                                #pymolfile.write('distance pair%s, %s and name CA, %s and name CA \n'%(str(paircounter),dynetan.toolkit.getSelFromNode(path[0][c], selobj),dynetan.toolkit.getSelFromNode(path[0][c+1], selobj)))
                                #pymolfile.write('group group%s, pair%s\n'%(str(paircounter), str(paircounter)))
                                #pymolfile.write('set dash_color, color%s, group%s \n'%(idx,str(paircounter)))
                                #option2
                                pymolfile.write('cgo_arrow %s and name CA, %s and name CA, color=color%s, radius=0.20, hradius=1, hlength=2, gap=0.6 \n'%(dynetan.toolkit.getSelFromNode(path[0][c], selobj),dynetan.toolkit.getSelFromNode(path[0][c+1], selobj), idx))
                            else:
                                pymolfile.write('cgo_arrow %s and name CA, %s and name CA, color=color%s, radius=0.20, hradius=1, hlength=2, gap=0.6 \n'%(dynetan.toolkit.getSelFromNode(path[0][c], selobj),dynetan.toolkit.getSelFromNode(path[0][c+1], selobj), idx))
                        binindex+=1
                    if G_causal[path[0][c]][path[0][c+1]][0]['weight']/te_sorted_edges[0][2].get('weight') == bins[-1]:
                        pymolfile.write('cgo_arrow %s and name CA, %s and name CA, color=color2, radius=0.20, hradius=1, hlength=2, gap=0.6 \n'%(dynetan.toolkit.getSelFromNode(path[0][c], selobj),dynetan.toolkit.getSelFromNode(path[0][c+1])))           
            paircounter+=1
            c+=1    
        pathcounter+=1     
        print()
    pymolfile.write('hide labels')
    pymolfile.close()       

