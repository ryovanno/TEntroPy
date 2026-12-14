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
from concurrent.futures import ProcessPoolExecutor, as_completed

def get_nodes_mapped_to_atomsels(traj, contact_mat, numNodes, nodesel='name CA'):
    '''   
    Map network nodes to MDAnalysis atom selections
    
    Args:
        traj (obj):
            MDAnalysis Universe object containing an MD trajectory
        contact_mat (numpy.ndarray obj):
            numpy array of ones and zeroes, where ones indicate a pair of residues are in contact
            has shape (numNodes, numNodes)
        numNodes (int):
            number of nodes in the network 
        
        Optional:
        nodesel (str): 
            MDAnalysis-compatible atomselection string specifying the nodes used for the network.
            default is all C-alpha atoms (name CA)
        
    Returns:
        dict: Dictionary mapping nodes to MDAnalysis-formatted atom selections
    '''
    #create node->atom sel dictionary 
    atom_indices_for_nodes=traj.select_atoms(nodesel).indices #uses all C-alphas as nodes    
    map_nodes_to_atomsels=dict() #dictionary for converting between node ID and PSF atom selection
    for n in range(0,numNodes):
        atomsel=traj.select_atoms('index %s'%atom_indices_for_nodes[n])
        selstring='segid %s and resname %s and resid %s and name %s'%(atomsel.segments.segids[0], atomsel.residues.resnames[0], atomsel.residues.resids[0], atomsel.atoms.names[0])
        map_nodes_to_atomsels.update({n:selstring})
    return map_nodes_to_atomsels

def get_contact_pairs(contact_mat):
    '''   
    Extract pairs of nodes in contact (edges) from a user generated contact map
    
    Args:
        contact_mat (numpy.ndarray obj):
            numpy array of ones and zeroes, where ones indicate a pair of residues are in contact
            has shape (numNodes, numNodes)
    
    Returns:
        list: pairs of nodes in contact
    '''
    
    #Extract pairs of connected nodes from contact matrix
    contact_pairs_all=list(zip(np.where(contact_mat==1)[0],np.where(contact_mat==1)[1]))
    contact_pairs=[]
    for pair in contact_pairs_all:
        if pair[0]>pair[1]:
            contact_pairs.append(pair)
    return contact_pairs

class NodesTimeseries:
    '''   
    Extract the timeseries for each node from the MD trajectory
    
    Args:
        traj (obj):
            MDAnalysis Universe object containing an MD trajectory
        numNodes (int):
            number of nodes in the network  
        first (int):
            first frame to include in analysis
        last (int):
            last frame to include in analysis
        
        Optional:
        step (int):
            distance between consecutive frames in the trajectory
            default is 1
    
    Attributes:
        all_nodes_fluctuations (ndarray obj): numpy array with shape (numNodes, nframes) with the magnitude of fluctuations for each residue computed for the whole trajectory
        nbins (int): number of bins
        binsize (float): width of the bin in angstroms
        bins (list): boundaries for each bin
    '''
        
    def __init__(self, traj, numNodes, first, last, step=1):
        self.traj = traj
        self.numNodes = numNodes
        self.first = first
        self.last = last
        self.step = step
        
        #Get timeseries of fluctuations for each node
        self.all_nodes_fluctuations=[]
        all_nodes_positions_timeseries=[]
        for ts in (self.traj).trajectory[self.first:self.last:self.step]:
            all_nodes_positions=traj.select_atoms('name CA').positions
            all_nodes_positions_timeseries.append(all_nodes_positions)

        all_nodes_ref=np.asarray(all_nodes_positions_timeseries[0]) #use first frame as reference
        all_nodes_fluct_vector = np.asarray(all_nodes_positions_timeseries)-all_nodes_ref
        DR=np.linalg.norm(all_nodes_fluct_vector,axis=2) #magnitude of fluctuations
        self.all_nodes_fluctuations = DR.T       
        
        #Outputs the recommended number of bins based on the magnitude of node fluctuations
        self.nbins=int(np.mean(self.all_nodes_fluctuations)*(1+np.log2(numNodes)))
        min_fluct=math.ceil(np.amin(self.all_nodes_fluctuations))
        max_fluct=math.ceil(np.amax(self.all_nodes_fluctuations))
        self.binsize=(max_fluct-min_fluct)/self.nbins
        self.bins=[b for b in np.arange(0,self.nbins*self.binsize,self.binsize)]
        
def get_binned_timeseries(numNodes, all_nodes_fluctuations, bins, binsize):
    
    '''    
    Bin the fluctuations for the timeseries of each node
    
    Args:
        numNodes (int):
            number of nodes in the network
        all_nodes_fluctuations (ndarray obj):
            numpy array with shape (numNodes, nframes) with the magnitude of fluctuations for each residue computed for the whole trajectory
        bins (list): 
            boundaries for each bin
        binsize (float): 
            width of the bin in angstroms
        
    
    Returns:
        list: List of lists with shape (numNodes, nframes) with timeseries of binned fluctuations for each node
        In the workflow, idividual sublists are converted into numpy arrays in the construct_causal_network function
    '''
    
    #Generate binned timerseries array for each node
    all_nodes_fluctuations_binned=[]
    for n in range(0,numNodes):
        node_fluctuations_binned=[]
        for f in all_nodes_fluctuations[n]:
            a=False
            bn=0 #bin number
            for b in bins:
                if float(b)<=float(f)<float(b)+binsize:
                    node_fluctuations_binned.append(bn)
                    a=True
                bn+=1
            if a==False: #Check to make sure all values are in a bin
                raise Exception('Error: Increase range of bins to encompass all fluctuation values')
        all_nodes_fluctuations_binned.append(node_fluctuations_binned)
    return all_nodes_fluctuations_binned

@njit(cache=True)
def get_probabilities(X, Y, triples, pairs, uniq,tau):
    '''    
    Compute probabilities required for the TE calculation
    
    Args:
        X (ndarray obj):
            timeseries X containing binned fluctuations
        Y (ndarray obj):
            timeseries Y containing binned fluctuations
        triples (ndarray obj): 
            all possible combinations of binned values at X_t+tau, X_t, and Y_t
        pairs (ndarray obj): 
            all possible combinations of pairs of binned values at (X_t+tau, X_t) and (X_t, Y_t)
        uniq (ndarray obj):
            all possible bin values
        tau (int):
            time lag
            
    Returns:
        p_triple (ndarray obj): probability bin sets for timseries configurations (X_t+tau, X_t, Y_t) 
        p_x_forward (ndarray obj): probability of bin pairs for timseries pairs (X_t+tau, X_t)
        p_x_y (ndarray obj): probability of bin pairs for timeseries pairs (X_t, Y_t)
        p_x (ndarray obj): probability of each bin value for timeseries X    
    '''
    
    #initializes counters
    triple_counts = np.zeros(len(triples)) # x_n+1, x_n, and y_n
    x_forward_counts = np.zeros(len(pairs)) # x_n+1, x_n
    x_y_counts = np.zeros(len(pairs)) # x_n, y_n
    x_counts = np.zeros(len(uniq))

    for n in range(0,len(X)):
        if n<len(X)-tau:
            trip_vals = np.array([X[n+tau], X[n], Y[n]])
            x_forward_vals = np.array([X[n+tau], X[n]])
            for b in range(0,len(triples)):
                if trip_vals[0]==triples[b][0] and trip_vals[1]==triples[b][1] and trip_vals[2]==triples[b][2]:
                    triple_counts[b]+=1
            for b in range(0,len(pairs)):
                if x_forward_vals[0] == pairs[b][0] and x_forward_vals[1]==pairs[b][1]:
                    x_forward_counts[b]+=1   
            x_y_vals = np.array([X[n], Y[n]])
            x_vals = X[n]
            for b in range(0,len(pairs)):           
                if x_y_vals[0] == pairs[b][0] and x_y_vals[1]==pairs[b][1]:
                    x_y_counts[b]+=1
            for b in range(0,len(uniq)):
                if x_vals == uniq[b]:
                    x_counts[b]+=1

    p_triple = triple_counts/(len(X)-tau)
    p_x_forward = x_forward_counts/(len(X)-tau)
    p_x_y = x_y_counts/(len(X)-tau)
    p_x = x_counts/(len(X)-tau)

    return p_triple, p_x_forward, p_x_y, p_x

@njit(cache=True)
def get_transfer_entropy(triples, pairs, uniq, triple_probs, x_forward_probs, x_y_probs, x_probs):
    '''    
    Compute transfer entropy
    
    Args:
        triples (ndarray obj): 
            all possible combinations of binned values at X_t+tau, X_t, and Y_t
        pairs (ndarray obj): 
            all possible combinations of pairs of binned values at (X_t+tau, X_t) and (X_t, Y_t)
        uniq (ndarray obj):
            all possible bin values
        triple_probs (ndarray obj): 
            probability bin sets for timseries configurations (X_t+tau, X_t, Y_t) 
        x_forward_probs (ndarray obj): 
            probability of bin pairs for timseries pairs (X_t+tau, X_t)
        x_y_probs (ndarray obj): 
            probability of bin pairs for timeseries pairs (X_t, Y_t)
        x_probs (ndarray obj): 
            probability of each bin value for timeseries X   
        
    Returns:
        float: transfer entropy 
    '''
    
    TE = 0
    for i in range(0, len(triples)): # sum over all states of x_n+1, x_n, and y_n
        xn1, xn, yn = int(triples[i][0]), int(triples[i][1]), int(triples[i][2])
        p_triple = triple_probs[i]

        j1=np.where(pairs[:,0]==xn1)[0]
        j2=np.where(pairs[:,1]==xn)[0]
        for indx in j1:
            if indx in j2:
                j=indx
        p_x_forward = x_forward_probs[j]

        k1 = np.where(pairs[:,0]==xn)[0]
        k2 = np.where(pairs[:,1]==yn)[0]
        for indx in k1:
            if indx in k2:
                k=indx        
        p_x_y = x_y_probs[k]

        l = np.where(uniq==xn)[0][0]
        p_x = x_probs[l]

        if p_triple!=0 and p_x_forward!=0 and p_x_y!=0 and p_x!=0:
            TE += p_triple*np.log2((p_triple*p_x)/(p_x_y*p_x_forward))

    return TE

@njit(cache=True)
def get_TE_shuffled(N,X,Y,triples, pairs, uniq, tau, seed):
    '''    
    Compute shuffled transfer entropy
    
    Args:
        N (int):
            number of times to reshuffle timeseries Y
        X (ndarray obj):
            timeseries X containing binned fluctuations
        Y (ndarray obj):
            timeseries Y containing binned fluctuations
        triples (ndarray obj): 
            all possible combinations of binned values at X_t+tau, X_t, and Y_t
        pairs (ndarray obj): 
            all possible combinations of pairs of binned values at (X_t+tau, X_t) and (X_t, Y_t)
        uniq (ndarray obj):
            all possible bin values
        tau (int):
            time lag
        seed (int):
            random seed for generating shuffled timeseries
            
    Returns:
        int: shuffled transfer entropy
    '''
    
    
    np.random.seed(seed) #set random seed for reproducibility
    shuffled_TE_runningsum = 0
    for n in range(0,N):
        Y_shuff = np.random.choice(Y, len(Y),replace=False)
        triple_rand, x_forward_rand, x_y_rand, x_rand = get_probabilities(X, Y_shuff, triples, pairs, uniq,tau)
        random_TE = get_transfer_entropy(triples, pairs, uniq, triple_rand, x_forward_rand, x_y_rand, x_rand)
        shuffled_TE_runningsum+=random_TE

    TE_shuffled = shuffled_TE_runningsum/N

    return TE_shuffled

@njit(cache=True)
def get_maximal_TE(pairs, uniq, x_forward_probs, x_probs):
    '''    
    Compute maximal transfer entropy or entropy rate
    
    Args:
        pairs (ndarray obj): 
            all possible combinations of pairs of binned values at (X_t+tau, X_t) and (X_t, Y_t)
        uniq (ndarray obj):
            all possible bin values
        x_forward_probs (ndarray obj): 
            probability of bin pairs for timseries pairs (X_t+tau, X_t)
        x_probs (ndarray obj): 
            probability of each bin value for timeseries X   
        
    Returns:
        float: maximal transfer entropy 
    '''
    
    max_TE = 0
    for i in range(0,len(pairs)):
        xn1, xn = int(pairs[i][0]), int(pairs[i][1])

        j1=np.where(pairs[:,0]==xn1)[0]
        j2=np.where(pairs[:,1]==xn)[0]
        for indx in j1:
            if indx in j2:
                j=indx
        p_x_forward = x_forward_probs[j]


        l = np.where(uniq==xn)[0][0]
        p_x = x_probs[l]        

        if p_x_forward!=0 and p_x != 0:
            max_TE += - p_x_forward*np.log2(p_x_forward/p_x)
    return max_TE

@njit(cache=True)
def get_normalized_TE(X, Y, triples, pairs, uniq, tau, N, seed):
    '''    
    Compute the normalized transfer entropy and all the components it comprises
    
    Args:
        X (ndarray obj):
            timeseries X containing binned fluctuations
        Y (ndarray obj):
            timeseries Y containing binned fluctuations
        triples (ndarray obj): 
            all possible combinations of binned values at X_t+tau, X_t, and Y_t
        pairs (ndarray obj): 
            all possible combinations of pairs of binned values at (X_t+tau, X_t) and (X_t, Y_t)
        uniq (ndarray obj):
            all possible bin values
        tau (int):
            time lag
        N (int):
            number of times to reshuffle timeseries Y
        seed (int):
            random seed for generating shuffled timeseries
        
    Returns:
        normalized_TE (float): normalized transfer entropy
        TE_eff (float): effective transfer entropy
        TE (float): transfer entropy
        maximal_TE (float): maximal transfer entropy (entropy rate)
        TE_shuffled (float): shuffled transfer entropy - useful for gauging scale of noise   
    '''
    
    triple_probs, x_forward_probs, x_y_probs, x_probs = get_probabilities(X, Y, triples, pairs, uniq, tau)

    TE = get_transfer_entropy(triples, pairs, uniq, triple_probs, x_forward_probs, x_y_probs, x_probs) #Gives TE of Y->X

    if N!=0:
        TE_shuffled = get_TE_shuffled(N, X, Y, triples, pairs, uniq, tau, seed)
        TE_eff = TE - TE_shuffled
    else:
        TE_eff = TE

    maximal_TE = get_maximal_TE(pairs, uniq, x_forward_probs, x_probs)

    tol=0.00001 #tolerance 
    if maximal_TE <= TE and maximal_TE==0:
        TE_eff=0
        normalized_TE=0        
    elif maximal_TE < tol:
        TE_eff=0
        maximal_TE=0
        normalized_TE=0
    elif TE_eff < tol:
        TE_eff = 0
        normalized_TE=0
    else:
        normalized_TE = TE_eff/maximal_TE
    
    return normalized_TE, TE_eff, TE, maximal_TE, TE_shuffled  


def compute_TE_edge_values(nbins, X, Y, tau, N, seed):
    '''    
    Compute all components of the forward and reverse normalized transfer entorpy used for assigning edge values 
    
    Args:
        nbins (int): 
            number of bins
        X (ndarray obj):
            timeseries X containing binned fluctuations
        Y (ndarray obj):
            timeseries Y containing binned fluctuations
        tau (int):
            time lag
        N (int):
            number of times to reshuffle timeseries Y
        seed (int):
            random seed for generating shuffled timeseries
        
    Returns:
        normalized_TE_yx (float): normalized transfer entropy from Y->X
        normalized_TE_xy (float): normalized transfer entropy from X->Y
        
        TE_eff_yx (float): effective transfer entropy from Y->X
        TE_eff_xy (float): effective transfer entropy from X->Y
        
        TE_yx (float): transfer entropy from Y->X
        TE_xy (float): transfer entropy from X->Y
        
        maximal_TE_x (float): maximal transfer entropy (entropy rate) of timeseries X
        maximal_TE_y (float): maximal transfer entropy (entropy rate) of timeseries Y
             
        TE_shuffled_yx (float): shuffled transfer entropy - useful for gauging scale of noise shuffling timeseries Y #DOUBLE CHECK
        TE_shuffled_xy (float): shuffled transfer entropy - useful for gauging scale of noise shuffling timeseries X
    '''
    
    #Generate bins for probabilities
    triples = np.array(list(itertools.product(np.arange(0,nbins), repeat=3))) # generates all possible values for  x_n+1, x_n, and y_n
    pairs = np.array(list(itertools.product(np.arange(0,nbins), repeat=2))) # generates all possible values for (x_n+1, x_n) and (x_n, y_n)
    uniq = np.unique(pairs) #list of all unique values    
    normalized_TE_yx, TE_eff_yx, TE_yx, maximal_TE_x, TE_shuffled_yx = get_normalized_TE(X, Y, triples, pairs, uniq, tau, N, seed)
    normalized_TE_xy, TE_eff_xy, TE_xy, maximal_TE_y, TE_shuffled_xy = get_normalized_TE(Y, X, triples, pairs, uniq, tau, N, seed)

    return normalized_TE_yx, normalized_TE_xy, TE_eff_yx, TE_eff_xy, TE_yx, TE_xy, maximal_TE_x, maximal_TE_y, TE_shuffled_yx, TE_shuffled_xy                

def _add_pair_to_causal_graphs(G_causal, G_causal_net, pair, norm_TE_21, norm_TE_12, TE_eff_21, TE_eff_12, TE_21, TE_12, maximal_TE_1, maximal_TE_2, TE_shuffled_21, TE_shuffled_12, all_vals):
    '''
    Populate G_causal and G_causal_net with the TE values computed for a single contact pair.
    '''

    #populate the causal graph with forward and reverse TE edgeweights
    G_causal.add_weighted_edges_from([(pair[0],pair[1],norm_TE_12),(pair[1],pair[0],norm_TE_21)])

    if all_vals==True:
        #Add other attributes to the G_causal object
        G_causal[pair[0]][pair[1]][0]['TE_eff'], G_causal[pair[0]][pair[1]][0]['TE'], G_causal[pair[0]][pair[1]][0]['maximal_TE'], G_causal[pair[0]][pair[1]][0]['TE_shuff'] = TE_eff_12, TE_12, maximal_TE_2, TE_shuffled_12
        G_causal[pair[1]][pair[0]][0]['TE_eff'], G_causal[pair[1]][pair[0]][0]['TE'], G_causal[pair[1]][pair[0]][0]['maximal_TE'], G_causal[pair[1]][pair[0]][0]['TE_shuff'] = TE_eff_21, TE_21, maximal_TE_1, TE_shuffled_21

    #populate net causal graph with net edge values
    if norm_TE_12 - norm_TE_21 > 0:
        G_causal_net.add_weighted_edges_from([(pair[0],pair[1],norm_TE_12-norm_TE_21)])
    elif norm_TE_21 - norm_TE_12 > 0:
        G_causal_net.add_weighted_edges_from([(pair[1],pair[0],norm_TE_21-norm_TE_12)])
    else:
        G_causal_net.add_weighted_edges_from([(pair[1],pair[0],0)])

def _compute_pair_TE_task(task):
    '''
    Worker-process entry point used by construct_causal_network when n_jobs != 1.

    Must be a top-level (picklable) function so it can be shipped to worker
    processes by ProcessPoolExecutor.

    Args:
        task (tuple): (pair, node1_timeseries, node2_timeseries, tau, N_shuff, seed, nbins)

    Returns:
        tuple: (pair, norm_TE_21, norm_TE_12, TE_eff_21, TE_eff_12, TE_21, TE_12, maximal_TE_1, maximal_TE_2, TE_shuffled_21, TE_shuffled_12)
    '''
    pair, node1_timeseries, node2_timeseries, tau, N_shuff, seed, nbins = task
    edge_vals = compute_TE_edge_values(nbins, node1_timeseries, node2_timeseries, tau, N_shuff, seed)
    return (pair,) + edge_vals

def construct_causal_network(numNodes, contact_pairs, all_nodes_fluctuations_binned, tau, N_shuff, seed, nbins, all_vals=True, n_jobs=1):
    '''
    Generate causal network by computing normalized transfer entropy for each pair of contacting nodes

    Args:
        numNodes (int):
            number of nodes in network
        contact pairs (list):
            pairs of nodes in contact
        all_nodes_fuctuations_binned (list):
            list of lists with shape (numNodes, nframes) with timeseries of binned fluctuations for each node
        tau (int):
            time lag
        N_shuff (int):
            number of times to reshuffle timeseries Y
        seed (int):
            random seed for generating shuffled timeseries
        nbins (int):
            number of bins

        Optional:
        all_vals (bool):
            whether to save all components of the normalized transfer entropy to the NetworkX graph object
            default is True
        n_jobs (int):
            number of worker processes used to compute per-pair TE values.
            default is 1 (serial). Set to -1 to use all available CPU cores, 
            or to any integer > 1 to use that many worker processes.

    Returns:
        G_causal (obj): bidirectional NetworkX graph object with the normalized forward and reverse TE for each pair of contacting nodes
        G_causal_net (obj): NetworkX graph object with one edge between each pair of contacting nodes representing the net causal normalized TE between them
    '''

    #Initialize NetworkX graph objects
    G_causal = nx.MultiDiGraph() #initialize TE weighted MultiDiGraph object
    G_causal.add_nodes_from(np.arange(0,numNodes))

    G_causal_net = nx.MultiDiGraph()
    G_causal_net.add_nodes_from(np.arange(0,numNodes))

    if n_jobs is None:
        n_jobs = 1

    if n_jobs == 1:
        #Get TE values for each edge
        p=0
        for pair in contact_pairs:

            node1_timeseries=np.asarray(all_nodes_fluctuations_binned[pair[0]])
            node2_timeseries=np.asarray(all_nodes_fluctuations_binned[pair[1]])

            edge_vals = compute_TE_edge_values(nbins, node1_timeseries, node2_timeseries, tau, N_shuff, seed)
            _add_pair_to_causal_graphs(G_causal, G_causal_net, pair, *edge_vals, all_vals=all_vals)
            p+=1

            clear_output(wait=True)
            print('Current Progress:',np.round((p/len(contact_pairs))*100,2),"%")

    else:
        tasks = [
            (pair,
             np.asarray(all_nodes_fluctuations_binned[pair[0]]),
             np.asarray(all_nodes_fluctuations_binned[pair[1]]),
             tau, N_shuff, seed, nbins)
            for pair in contact_pairs
        ]

        max_workers = None if n_jobs in (-1, 0) else n_jobs
        results = {}
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(_compute_pair_TE_task, task) for task in tasks]
            p = 0
            for future in as_completed(futures):
                pair_result = future.result()
                results[pair_result[0]] = pair_result[1:]
                p += 1

                clear_output(wait=True)
                print('Current Progress:',np.round((p/len(contact_pairs))*100,2),"%")

        for pair in contact_pairs:
            _add_pair_to_causal_graphs(G_causal, G_causal_net, pair, *results[pair], all_vals=all_vals)

    return G_causal, G_causal_net

def get_normalized_TE_with_block_ave(X, Y, triples, pairs, uniq, tau):

    triple_probs, x_forward_probs, x_y_probs, x_probs = get_probabilities(X, Y, triples, pairs, uniq, tau)

    #Now the effective TE is simply the TE
    TE = get_transfer_entropy(triples, pairs, uniq, triple_probs, x_forward_probs, x_y_probs, x_probs) #Gives TE of Y->X

    maximal_TE = get_maximal_TE(pairs, uniq, x_forward_probs, x_probs)
    TE_eff=TE

    tol=0.00000001 #tolerance 
    if maximal_TE <= TE and maximal_TE==0:
        TE_eff=0
        normalized_TE=0        
    elif maximal_TE < tol or TE_eff < tol:
        TE_eff=0
        maximal_TE=0
        normalized_TE=0
    else:
        normalized_TE = TE_eff/maximal_TE
    #print('vals', normalized_TE, TE_eff, maximal_TE)
    return normalized_TE, TE_eff, maximal_TE

def compute_TE_edge_values_with_block_ave(nbins, X, Y, tau):

    #Generate bins for probabilities
    triples = np.array(list(itertools.product(np.arange(0,nbins), repeat=3))) # generates all possible values for  x_n+1, x_n, and y_n
    pairs = np.array(list(itertools.product(np.arange(0,nbins), repeat=2))) # generates all possible values for (x_n+1, x_n) and (x_n, y_n)
    uniq = np.unique(pairs) #list of all unique values    
    normalized_TE_yx, TE_eff_yx, maximal_TE_x = get_normalized_TE_with_block_ave(X, Y, triples, pairs, uniq, tau)
    normalized_TE_xy, TE_eff_xy, maximal_TE_y = get_normalized_TE_with_block_ave(Y, X, triples, pairs, uniq, tau)

    return normalized_TE_yx, normalized_TE_xy,  TE_eff_yx, TE_eff_xy, maximal_TE_x, maximal_TE_y          

def construct_causal_network_with_block_ave(numNodes, contact_pairs, all_nodes_fluctuations_binned, tau, nbins, n_blocks, all_vals):
    #Compute the causal networks with block averaging
    #removes the TE_shuff
    
    #Initialize NetworkX graph objects
    G_causal = nx.MultiDiGraph() #initialize TE weighted MultiDiGraph object
    G_causal.add_nodes_from(np.arange(0,numNodes)) 

    G_causal_net = nx.MultiDiGraph()
    G_causal_net.add_nodes_from(np.arange(0,numNodes)) 
    
    total_len=len(all_nodes_fluctuations_binned[0])
    block_size = int(total_len/n_blocks) #block size will be rounded to the nearest integer
    print(block_size)
    
    #Divide frame numbers into blocks
    n=1
    b=0
    b_list=[]
    b_list.append(0)
    for block in range(0,n_blocks):
        b=b+block_size
        b_list.append(b)
        if n==n_blocks and b != total_len:
            warnings.warn('Unequal block size: For best results, please select a block size by which the number of frames is divisible')
        n+=1
    #Get TE values for each edge        
    p=0
    for pair in contact_pairs:
        norm_TE_21_list, norm_TE_12_list, TE_eff_21_list, TE_eff_12_list, maximal_TE_1_list, maximal_TE_2_list = [], [], [], [], [], []
        for block in range(0,n_blocks):
            #print('all_len', len(all_nodes_fluctuations_binned[pair[0]]))
            #print('blockrange', b_list[block], b_list[block+1])
            node1_timeseries=np.asarray(all_nodes_fluctuations_binned[pair[0]][b_list[block]:b_list[block+1]])
            node2_timeseries=np.asarray(all_nodes_fluctuations_binned[pair[1]][b_list[block]:b_list[block+1]])
            #print('ts len', len(node2_timeseries))

            norm_TE_21, norm_TE_12, TE_eff_21, TE_eff_12, maximal_TE_1, maximal_TE_2 = compute_TE_edge_values_with_block_ave(nbins, node1_timeseries, node2_timeseries, tau)
            #print('blocks',block, max(node1_timeseries),max(node2_timeseries))
            norm_TE_21_list.append(norm_TE_21)
            norm_TE_12_list.append(norm_TE_12)
            TE_eff_21_list.append(TE_eff_21)
            TE_eff_12_list.append(TE_eff_12)
            maximal_TE_2_list.append(maximal_TE_2)
            maximal_TE_1_list.append(maximal_TE_1)
        
        norm_TE_21_ave, norm_TE_12_ave, TE_eff_21_ave, TE_eff_12_ave = np.mean(norm_TE_21_list), np.mean(norm_TE_12_list), np.mean(TE_eff_21_list), np.mean(TE_eff_12_list)
        
        #populate the causal graph with forward and reverse TE edgeweights
        G_causal.add_weighted_edges_from([(pair[0],pair[1],norm_TE_12_ave),(pair[1],pair[0],norm_TE_21_ave)])

        #Add other attributes to the G_causal object
        G_causal[pair[0]][pair[1]][0]['TE_eff_ave'] = TE_eff_12_ave
        G_causal[pair[1]][pair[0]][0]['TE_eff_ave'] = TE_eff_21_ave 
        
        if all_vals == True:
            G_causal[pair[0]][pair[1]][0]['norm_TE_all'], G_causal[pair[0]][pair[1]][0]['TE_eff_all'], G_causal[pair[0]][pair[1]][0]['maximal_TE'] = norm_TE_12_list, TE_eff_12_list, maximal_TE_2_list,
            G_causal[pair[1]][pair[0]][0]['norm_TE_all'], G_causal[pair[1]][pair[0]][0]['TE_eff_all'], G_causal[pair[1]][pair[0]][0]['maximal_TE'] = norm_TE_21_list, TE_eff_21_list, maximal_TE_1_list, 

        #populate net causal graph with net edge values
        if norm_TE_12_ave - norm_TE_21_ave > 0: 
            G_causal_net.add_weighted_edges_from([(pair[0],pair[1],norm_TE_12_ave-norm_TE_21_ave)])
        elif norm_TE_21 - norm_TE_12 > 0:
            G_causal_net.add_weighted_edges_from([(pair[1],pair[0],norm_TE_21_ave-norm_TE_12_ave)])
        else:
            G_causal_net.add_weighted_edges_from([(pair[1],pair[0],0)])
        p+=1

        clear_output(wait=True)        
        print('Current Progress:',np.round((p/len(contact_pairs))*100,2),"%")

    return G_causal, G_causal_net


@njit
def get_probabilities_for_MI(X,Y,pairs,uniq): #symmetric so order of X and Y don't matter
    #initializes counters
    x_y_counts = np.zeros(len(pairs)) # x_n, y_n
    x_counts = np.zeros(len(uniq))
    y_counts = np.zeros(len(uniq))

    for n in range(0,len(X)):
        x_y_vals = np.array([X[n], Y[n]])
        for b in range(0,len(pairs)):           
            if x_y_vals[0] == pairs[b][0] and x_y_vals[1]==pairs[b][1]:
                x_y_counts[b]+=1

        x_vals = X[n]
        y_vals = Y[n]
        for b in range(0,len(uniq)):
            if x_vals == uniq[b]:
                x_counts[b]+=1 
            if y_vals == uniq[b]:
                y_counts[b]+=1

    p_x_y = x_y_counts/len(X)
    p_x = x_counts/len(X)
    p_y = y_counts/len(Y)

    return p_x_y, p_x, p_y

@njit
def get_mutual_information(X,Y,pairs,uniq):

    x_y_probs, x_probs, y_probs = get_probabilities_for_MI(X, Y, pairs,uniq)
    MI = 0
    for i in range(0, len(pairs)): # sum over all states of x_n, y_n
        xn, yn = int(pairs[i][0]), int(pairs[i][1])

        j1=np.where(pairs[:,0]==xn)[0]
        j2=np.where(pairs[:,1]==yn)[0]
        for indx in j1:
            if indx in j2:
                j=indx
        p_x_y = x_y_probs[j]


        k = np.where(uniq==xn)[0][0]
        p_x = x_probs[k]

        l = np.where(uniq==yn)[0][0]
        p_y = y_probs[l]        

        if p_x_y!=0 and p_x!=0 and p_y!=0:
            MI += p_x_y*np.log2((p_x_y)/(p_x*p_y))
    return MI


def compute_MI_edge_values(nbins, X, Y):

    #Generate bins for probabilities
    pairs = np.array(list(itertools.product(np.arange(0,nbins), repeat=2))) # generates all possible values for (x_n+1, x_n) and (x_n, y_n)
    uniq = np.unique(pairs) #list of all unique values    
    MI = get_mutual_information(X, Y, pairs, uniq)
    return MI

def construct_MI_network(numNodes, contact_pairs, all_nodes_fluctuations_binned, nbins):

    #Initialize NetworkX graph objects

    G_MI = nx.MultiGraph() # initialize MI weighted MultiGraph object
    G_MI.add_nodes_from(np.arange(0,numNodes))

    #Get TE values for each edge        
    p=0
    for pair in contact_pairs:
        #clear_output(wait=True)
        node1_timeseries=np.asarray(all_nodes_fluctuations_binned[pair[0]])
        node2_timeseries=np.asarray(all_nodes_fluctuations_binned[pair[1]])

        MI = compute_MI_edge_values(nbins, node1_timeseries, node2_timeseries)

        #populate MI graph object
        G_MI.add_weighted_edges_from([(pair[0],pair[1],MI)])
        p+=1
        
        clear_output(wait=True)
        print('Current Progress:',np.round((p/len(contact_pairs))*100,2),"%")   
    return G_MI

def compute_average_networks(G_causal_filelist, contact_pairs, numNodes):
    #Initialize NetworkX graph objects
    G_causal_ave = nx.MultiDiGraph() #initialize TE weighted MultiDiGraph object
    G_causal_ave.add_nodes_from(np.arange(0,numNodes)) 

    G_causal_net_ave = nx.MultiDiGraph()
    G_causal_net_ave.add_nodes_from(np.arange(0,numNodes)) 

    for pair in contact_pairs:
        edge_all_reps_01=[]
        edge_all_reps_10=[]

        for f in range(0,len(G_causal_filelist)):

            with open(G_causal_filelist[f], 'rb') as net_file:
                G_causal=pickle.load(net_file)
            
            edge_01=G_causal[pair[0]][pair[1]][0]['weight']
            edge_all_reps_01.append(edge_01)
            
            edge_10=G_causal[pair[1]][pair[0]][0]['weight']
            edge_all_reps_10.append(edge_10)

        #populate G_causal_ave
        G_causal_ave.add_weighted_edges_from([(pair[0],pair[1], np.mean(edge_all_reps_01)), (pair[1],pair[0], np.mean(edge_all_reps_10))])
        #Calculate error across replicas
        G_causal_ave[pair[0]][pair[1]][0]['stdev'] = np.std(edge_all_reps_01) # You could also use SEM here depending on your goals.
        G_causal_ave[pair[1]][pair[0]][0]['stdev'] = np.std(edge_all_reps_10)
        
        #populate G_causal_net_ave graph with net edge values
        if np.mean(edge_all_reps_01) - np.mean(edge_all_reps_10) > 0: 
            G_causal_net_ave.add_weighted_edges_from([(pair[0],pair[1],np.mean(edge_all_reps_01)-np.mean(edge_all_reps_10))])
        elif np.mean(edge_all_reps_10) - np.mean(edge_all_reps_01) > 0:
            G_causal_net_ave.add_weighted_edges_from([(pair[1],pair[0],np.mean(edge_all_reps_10)-np.mean(edge_all_reps_01))])
        else:
            G_causal_net_ave.add_weighted_edges_from([(pair[1],pair[0],0)])

    return G_causal_ave, G_causal_net_ave

def visualize_causal_edges(G_causal_net, map_nodes_to_atomsels, filename):
    '''    
    Generates a PyMOL-compatible script to visualize net causal edges
    
    Args:
        G_causal_net (obj): 
            NetworkX graph object with one edge between each pair of contacting nodes representing the net causal normalized TE between them 
        map_nodes_to_atomsels (dict):
            dictionary mapping nodes to MDAnalysis-formatted atom selections
        filename (str):
            name of PyMOL output script for visualizing net causal edges
             
    Returns:
        list: top causal edges ranked from highest to lowest net TE
     '''
    
    #write out sorted list of net te edges to output and to PyMOL script
    net_te_sorted_edges = sorted(G_causal_net.edges(data=True),key=lambda w: w[2].get('weight'), reverse=True)

    #Write pymol output for the most causal net edges
    pymolfile=open(filename,'w')
    pymolfile.write('run cgo_arrow.py \n')
    pymolfile.write('set sphere_scale, 0.6 \n')
    colors='[0.741176471, 0.501960784, 0.890196078]','[0.66,0.27,0.13]'  #['[0,78,255]','[255,64,64]'] red blue
    p=0
    for color in colors:
        pymolfile.write('set_color color%s=%s\n'%(str(p),colors[p]))
        p+=1

    uniq_nodes=[]
    top_causal_edges=[]
    bins=[0.15, 0.5, 1.0] #can change this based on the range of values present in the data
    
    for edge_index in range(0,len(net_te_sorted_edges)):
        n1=net_te_sorted_edges[edge_index][0]
        n2=net_te_sorted_edges[edge_index][1]
                             
        binindex=0
        for b in bins[0:-1]:
            if float(b)<= net_te_sorted_edges[edge_index][2].get('weight')/net_te_sorted_edges[0][2].get('weight') < bins[binindex+1]:
                idx=bins.index(b)
                pymolfile.write('cgo_arrow %s, %s, color=color%s, radius=0.20, hradius=1, hlength=2, gap=0.6 \n'%(map_nodes_to_atomsels[n1],map_nodes_to_atomsels[n2], idx))                            
                #print(edge_index, net_te_sorted_edges[edge_index][2].get('weight')/net_te_sorted_edges[0][2].get('weight'), idx)
                #This reduces the number of lines of pymol code, so it'll run more quickly
                if n1 not in uniq_nodes:
                    pymolfile.write('show spheres, %s \n'%map_nodes_to_atomsels[n1])
                    uniq_nodes.append(n1)
                if n2 not in uniq_nodes:
                    pymolfile.write('show spheres, %s \n'%map_nodes_to_atomsels[n2])
                    uniq_nodes.append(n2)   
            binindex+=1
        if net_te_sorted_edges[edge_index][2].get('weight')/net_te_sorted_edges[0][2].get('weight') == bins[-1]:
            pymolfile.write('cgo_arrow %s, %s, color=color1, radius=0.20, hradius=1, hlength=2, gap=0.6 \n'%(map_nodes_to_atomsels[n1],map_nodes_to_atomsels[n2])) 
            pymolfile.write('show spheres, %s or %s \n'%(map_nodes_to_atomsels[n1],map_nodes_to_atomsels[n2]))              
        top_causal_edges.append([map_nodes_to_atomsels[n1], map_nodes_to_atomsels[n2], net_te_sorted_edges[edge_index][2].get('weight')])          
                           
    pymolfile.close()  
    #return a list of the top causal edges
    return top_causal_edges

def get_top_MI_edges(G_MI, map_nodes_to_atomsels, frac_max=0.2, filename='3clpro_apo/high_mi_edges.txt', arrow_color='blue'):
    #write out sorted list of MI edges to output and to PyMOL script
    MI_sorted_edges = sorted(G_MI.edges(data=True),key=lambda w: w[2].get('weight'), reverse=True)
    
    #Write pymol output for the highest MI edges
    pymolfile=open(filename,'w')
    pymolfile.write('run cgo_arrow.py \n')
    pymolfile.write('set sphere_scale, 0.6 \n')
    uniq_nodes=[]
    top_MI_edges=[]
    for edge_index in range(0,len(MI_sorted_edges)):
        n1=MI_sorted_edges[edge_index][0]
        n2=MI_sorted_edges[edge_index][1]

        if MI_sorted_edges[edge_index][2].get('weight') > frac_max*MI_sorted_edges[0][2].get('weight'): #if edge weight is greater than half the maximum value net_te_sorted_edges[0][2].get('weight')
            pymolfile.write('cgo_arrow %s, %s, color=%s, radius=0.20, hradius=1, hlength=2, gap=0.6 \n'%(map_nodes_to_atomsels[n1],map_nodes_to_atomsels[n2], arrow_color))
            #This reduces the number of lines of pymol code, so it'll run more quickly
            if n1 not in uniq_nodes:
                pymolfile.write('show spheres, %s \n'%map_nodes_to_atomsels[n1])
                uniq_nodes.append(n1)
            if n2 not in uniq_nodes:
                pymolfile.write('show spheres, %s \n'%map_nodes_to_atomsels[n2])
                uniq_nodes.append(n2)   
            top_MI_edges.append([n1, n2, MI_sorted_edges[edge_index][2].get('weight')])
    pymolfile.close()  
    #return a list of the top MI edges
    return top_MI_edges

class NodesFlux:  
    '''    
    Calculates and visualizes the flux of normalized TE through each node
    
    Args:
        numNodes (int):
            number of nodes in network 
        G_causal (obj):
            bidirectional NetworkX graph object with the normalized forward and reverse TE for each pair of contacting nodes
        map_nodes_to_atomsels (dict):
            dictionary mapping network nodes to atomselections based on the PSF 
        frac_max (float):
            fraction of maximum flux value (for all nodes) to include as strong broadcasters and receivers 
        filename (str):
            visualize the protein network by displaying the flux range of each node - strong broadcasters (blue), weak broadcasters (light blue), weak receivers (light red), and strong receivers (red
    
    Attributes:
        nodes_flux (ndarray): 
        broadcasters (list): nodes categorized as strong broadcasters
        weak_broadcasters (list): nodes categorized is weak broadcasters
        weak_receivers (list): nodes categorized as weak receivers
        receivers (list): nodes categorized as strong receivers
     '''

    #Calculate the flux for each node to identify transmitter and receiver nodes
    def __init__(self, numNodes, G_causal, map_nodes_to_atomsels, frac_max, filename):
        self.numNodes = numNodes #int
        self.G_causal = G_causal #NetworkX MultiDigraph
        self.map_nodes_to_atomsels = map_nodes_to_atomsels #dict
        self.frac_max = frac_max #float
        self.filename = filename #str
               
        self.nodes_flux=np.zeros(numNodes) #initialize array for node flux values
        for n in range(0,numNodes):
            flux=0
            neighbors=list(G_causal.neighbors(n))
            for neighbor in neighbors:
                if G_causal.has_edge(n, neighbor)==True: #outgoing flux
                    flux+=G_causal[n][neighbor][0]['weight'] #incororpate [0] for edge index
                if G_causal.has_edge(neighbor, n)==True: #incoming flux
                    flux-=G_causal[neighbor][n][0]['weight']
            self.nodes_flux[n]=flux

        #sort nodes by flux value into transmitters and receivers
        self.broadcasters=[]
        self.weak_broadcasters=[]
        self.weak_receivers=[]
        self.receivers=[]
        pymolfile=open(filename,'w')
        pymolfile.write('set sphere_scale, 0.6\n')

        for n in range(0,len(self.nodes_flux)):
            if self.nodes_flux[n]>frac_max*max(self.nodes_flux):
                self.broadcasters.append(n)
                pymolfile.write('show spheres, %s \n'%map_nodes_to_atomsels[n])
                pymolfile.write('color blue, %s \n'%map_nodes_to_atomsels[n])
            elif 0<self.nodes_flux[n]<frac_max*max(self.nodes_flux):
                self.weak_broadcasters.append(n)
                pymolfile.write('show spheres, %s \n'%map_nodes_to_atomsels[n])
                pymolfile.write('color lightblue, %s \n'%map_nodes_to_atomsels[n])        
            elif 0>self.nodes_flux[n]>frac_max*min(self.nodes_flux):
                self.weak_receivers.append(n)
                pymolfile.write('show spheres, %s \n'%map_nodes_to_atomsels[n])
                pymolfile.write('color salmon, %s \n'%map_nodes_to_atomsels[n])
            elif self.nodes_flux[n]<frac_max*min(self.nodes_flux):
                self.receivers.append(n)
                pymolfile.write('show spheres, %s \n'%map_nodes_to_atomsels[n])
                pymolfile.write('color red, %s \n'%map_nodes_to_atomsels[n])
        pymolfile.close()

def sort_binding_site_residues_by_flux(binding_site_residues, G_causal,map_nodes_to_atomsels,numNodes):
    
    nodes_flux_site=[] #initialize array for node flux values
    for n in range(0,numNodes):
        flux=0
        neighbors=list(G_causal.neighbors(n))
        for neighbor in neighbors:
            if G_causal.has_edge(n, neighbor)==True: #outgoing flux
                flux+=G_causal[n][neighbor][0]['weight'] #incororpate [0] for edge index
            if G_causal.has_edge(neighbor, n)==True: #incoming flux
                flux-=G_causal[neighbor][n][0]['weight']
        resid = map_nodes_to_atomsels[n].split()[7]
        res_string = " ".join(map_nodes_to_atomsels[n].split()[0:8])
        
        if int(resid) in binding_site_residues:
            nodes_flux_site.append([res_string,flux])

    binding_site_residues_by_flux=sorted(nodes_flux_site,key=lambda t: t[1],reverse=True)
    return binding_site_residues_by_flux
