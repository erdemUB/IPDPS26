// ***********************************************************************
//
//            Grappolo: A C++ library for graph clustering
//               Mahantesh Halappanavar (hala@pnnl.gov)
//               Pacific Northwest National Laboratory
//
// ***********************************************************************
//
//       Copyright (2014) Battelle Memorial Institute
//                      All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//
// 1. Redistributions of source code must retain the above copyright
// notice, this list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright
// notice, this list of conditions and the following disclaimer in the
// documentation and/or other materials provided with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
// contributors may be used to endorse or promote products derived from
// this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
// FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
// COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
// INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
// BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
// LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
// ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
//
// ************************************************************************

#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <iostream>
#include <time.h>
#include <fstream>
#include <map>
#include <vector>
#include <atomic>
#include <algorithm>

using namespace std;

#define PRINT_DETAILED_STATS_

typedef struct /* the edge data structure */
{
    long head;
    long tail;
    double weight;
} edge;

typedef struct /* the graph data structure */
{
    long numVertices;        /* Number of columns                                */
    long sVertices;          /* Number of rows: Bipartite graph: number of S vertices; T = N - S */
    long numEdges;           /* Each edge stored twice, but counted once        */
    long * edgeListPtrs;     /* start vertex of edge, sorted, primary key        */
    edge * edgeList;         /* end   vertex of edge, sorted, secondary key      */
} graph;

void d2coloring(graph *G, unsigned long *coloring, long* zeta, long i, unsigned long& num_colors)
{
    long    NV        = G->numVertices;
    long    *vtxPtr   = G->edgeListPtrs;
    edge    *vtxInd   = G->edgeList;

    bool *is_color_used = (bool *)calloc(NV, sizeof(bool));
    bool *neighbor_comms = (bool *)calloc(NV, sizeof(bool));

    long adj1 = vtxPtr[i];
    long adj2 = vtxPtr[i+1];

    neighbor_comms[zeta[i]] = true;

    for (long j=adj1; j<adj2; j++) {
        unsigned long neigh_j = vtxInd[j].tail;
        long comm = zeta[neigh_j];
        if (comm != zeta[i]) { 
            neighbor_comms[zeta[neigh_j]] = true;
        }
    }

    for (long j=0; j<NV; j++) {
        unsigned long neigh_j = vtxInd[j].tail;
        if (neighbor_comms[zeta[neigh_j]]) {
            is_color_used[coloring[neigh_j] - 1] = true;
            long adj3 = vtxPtr[neigh_j];
            long adj4 = vtxPtr[neigh_j+1];

            for (long k = adj3; k < adj4; ++k)
            {
                unsigned long neigh_k = vtxInd[k].tail;
                if (neigh_k != i)
                {
                    is_color_used[coloring[neigh_k] - 1] = true;
                }
            }
        }
    }

    for (unsigned long j = 0; j < num_colors; ++j)
    {
        if (!is_color_used[j])
        {
            coloring[i] = j + 1;
            break;
        }
    }
    if (coloring[i] == 0) {
        #pragma omp critical 
        {
            coloring[i] = num_colors + 1;
            num_colors++;
        }
    }

    free(is_color_used);
    free(neighbor_comms);
}

int d2coloring(graph *G, unsigned long *coloring)
{
    long    NV        = G->numVertices;
    long    *vtxPtr   = G->edgeListPtrs;
    edge    *vtxInd   = G->edgeList;

    int *nodes = (int *) malloc(NV * sizeof(int));

    #pragma omp parallel for
    for (long i = 0; i < NV; ++i) {
        nodes[i] = i;
    }

    sort(nodes, nodes + NV,[&vtxPtr](int a, int b) {
        return vtxPtr[a+1] - vtxPtr[a] > vtxPtr[b+1] - vtxPtr[b];
    });

    coloring[nodes[0]] = 1;

    int next_color = 2;

    bool *is_color_used = (bool *) malloc(NV * sizeof(bool));

    for (int idx = 1; idx < NV; ++idx)
    {
        int i = nodes[idx];

        memset(is_color_used, 0, next_color * sizeof(bool));

        long adj1 = vtxPtr[i];
        long adj2 = vtxPtr[i+1];

        for (long j=adj1; j<adj2; j++) {
            unsigned long neigh_j = vtxInd[j].tail;
            if (coloring[neigh_j] > 0) {
                is_color_used[coloring[neigh_j] - 1] = true;
            }
            long adj3 = vtxPtr[neigh_j];
            long adj4 = vtxPtr[neigh_j+1];

            for (long k = adj3; k < adj4; ++k)
            {
                unsigned long neigh_k = vtxInd[k].tail;
                if (coloring[neigh_k] > 0)
                {
                    is_color_used[coloring[neigh_k] - 1] = true;
                }
            }
        }

        for (unsigned long j = 0; j < next_color-1; ++j)
        {
            if (!is_color_used[j])
            {
                coloring[i] = j + 1;
                break;
            }
        }
        if (coloring[i] == 0) {
            coloring[i] = next_color;
            next_color++;
        }

        
    }
    free(nodes);
    free(is_color_used);
    return next_color - 1;
}

bool parallelLouvainMethod(graph *G, long *C, int nThreads, double *totTime, int *numItr, double *currMod) {
    #ifdef PRINT_DETAILED_STATS_
    printf("Within parallelLouvainMethod()\n");
#endif
    if (nThreads < 1)
        omp_set_num_threads(1);
    else
        omp_set_num_threads(nThreads);
    int nT;
#pragma omp parallel
    {
        nT = omp_get_num_threads();
    }
#ifdef PRINT_DETAILED_STATS_
    printf("Actual number of threads: %d (requested: %d)\n", nT, nThreads);
#endif

    double time1, time2, time3, time4;

    time1 = omp_get_wtime();
    
    long    NV        = G->numVertices;

    long    *vtxPtr   = G->edgeListPtrs;
    edge    *vtxInd   = G->edgeList;

    long* zeta = (long *) malloc (NV * sizeof(long)); assert(zeta != 0);
    double *volNode = (double *) malloc(NV * sizeof(double));
    double *volCommunity = (double *) malloc(NV * sizeof(double));

    bool* isCurrent = (bool *) malloc(NV * sizeof(bool));
    bool* isNext = (bool *) malloc(NV * sizeof(bool));
    bool firstPass = true;

    unsigned long *coloring = (unsigned long*) malloc(NV * sizeof(unsigned long));

    #pragma omp parallel for
    for (long i=0; i<NV; i++) {
        double adj1 = vtxPtr[i];
        double adj2 = vtxPtr[i+1];
        double totalWt = 0;
        for(long j=adj1; j<adj2; j++) {
            totalWt += vtxInd[j].weight;
        }
        volNode[i] = totalWt;
        volCommunity[i] = totalWt;
        isCurrent[i] = true;
        zeta[i] = i;
        coloring[i] = 0;
    }

    double total = 0;
    #pragma omp parallel for reduction(+:total)
    for (long i=0; i<NV; i++) {
        total += volNode[i];
    }

    bool moved = false;
    bool change = false;

    std::vector<std::vector<double>> turboAffinity;
    std::vector<std::vector<uint64_t>> neigh_comm;

    turboAffinity.resize(nT);
    neigh_comm.resize(nT);
    for (auto &it : turboAffinity) {
        it.resize(NV);
    }

    auto volCommunityMinusNode = [&](uint64_t comm, uint64_t x) {
        double volC = 0.0;
        double volN = 0.0;
        volC = volCommunity[comm];
        if (zeta[x] == comm) {
            volN = volNode[x];
            return volC - volN;
        } else {
            return volC;
        }
    };

    auto modGain = [&](uint64_t u, uint64_t old_comm, uint64_t new_comm, double affinityC, double affinityD) {
        double volN = 0.0;
        volN = volNode[u];
        double delta =
            (affinityD - affinityC)
            + ((volCommunityMinusNode(old_comm, u) - volCommunityMinusNode(new_comm, u)) * volN)
                  / total;
        return delta;
    };

    int numItrs = 0;

    unsigned long numColors = 1;
    numColors = d2coloring(G, coloring);
    printf("Number of colors: %lu\n", numColors);

    time2 = omp_get_wtime();
    printf("Time to initialize: %3.3lf\n", time2-time1);

    auto movePhase = [&]() {
        do {
            
            numItrs++;
            moved = false;
            
            if (numItrs >= 2) {
                #pragma omp parallel for
                for (long i = 0; i < NV; ++i) {
                    isNext[i] = false;
                }
            }
            
            for (unsigned long color = 1; color < numColors + 1; ++color) {
                #pragma omp parallel for
                for (uint64_t u = 0; u < NV; ++u) {

                    if (!isCurrent[u] || coloring[u] != color) {
                        continue;
                    } 

                    uint64_t tid = omp_get_thread_num();
            
                    neigh_comm[tid].clear();
            
                    long adj1 = vtxPtr[u]; 
                    long adj2 = vtxPtr[u+1];

                    int curr_comm = zeta[u];

                    for (long j=adj1; j<adj2; j++) {
                        long neigh = vtxInd[j].tail;
                        long comm = zeta[neigh];
                        if (comm != curr_comm) {
                            turboAffinity[tid][comm] = 1;
                        }
                    }
                    
                    turboAffinity[tid][curr_comm] = 2;

                    for (long j=adj1; j<adj2; j++) {
                        
                        uint64_t v = vtxInd[j].tail;
                        
                        if (u != v) {
                            uint64_t comm = zeta[v];
                            if (turboAffinity[tid][comm] == 1) {
                                turboAffinity[tid][comm] = 2;
                                
                                neigh_comm[tid].push_back(comm);
                            }
                            else if (turboAffinity[tid][comm] == 0) {
                                continue;
                            }
                            turboAffinity[tid][comm] += vtxInd[j].weight;
                        }
                    }

            
                    int best_comm = curr_comm;
                    double deltaBest = 0;
                    
            
                    double affinityC = turboAffinity[tid][curr_comm];
            
                    for (int new_comm : neigh_comm[tid]) {
                        if (new_comm != curr_comm) {
                            double delta = modGain(u, curr_comm, new_comm, affinityC, turboAffinity[tid][new_comm]);
                            if (delta > deltaBest) {
                                deltaBest = delta;
                                best_comm = new_comm;
                            }
                        }
                        turboAffinity[tid][new_comm] = 0;
                    }

                    turboAffinity[tid][curr_comm] = 0;
                    
                    
                    if (deltaBest > 0) {
                        moved = true;
                        assert(best_comm != curr_comm);
                        zeta[u] = best_comm;
                        double volN = 0.0;
                        volN = volNode[u];
                        volCommunity[curr_comm] -= volN;
                        volCommunity[best_comm] += volN;
                        
                        d2coloring(G, coloring, zeta, u, numColors);

                        if (numItrs >= 2) {
                            for(long j=adj1; j<adj2; j++) {
                                isNext[vtxInd[j].tail] = true;
                            }
                        }
                        change = true;
            
                    }
                
                }
            }

            if (numItrs >= 2) {
                std::swap(isCurrent, isNext);
            }
            
        } while (moved);
    };
    time3 = omp_get_wtime();

    movePhase();

    time4 = omp_get_wtime();
   
    *totTime = time4 - time1;
    *numItr  = numItrs;

#ifdef PRINT_DETAILED_STATS_
    printf("========================================================================================================\n");
    printf("Total time for %d iterations is:  %3.3lf\n",numItrs, time4-time3);
    printf("========================================================================================================\n");
#endif

    #pragma omp parallel for 
    for (long i=0; i<NV; i++) {
        C[i] = zeta[i];
    }
    double* clusterWeightInternal = (double*)calloc(NV, sizeof(double));
    assert(clusterWeightInternal != 0);
    
    #pragma omp parallel for
    for (long i = 0; i < NV; i++) {
        long adj1 = vtxPtr[i];
        long adj2 = vtxPtr[i+1];
        for (long j = adj1; j < adj2; j++) {
            if (C[vtxInd[j].tail] == C[i]) {
                if (vtxInd[j].tail <= i) {
                    clusterWeightInternal[i] += vtxInd[j].weight;
                }
            }
        }
    }

    // Calculate modularity
    double q = 0.0;
    #pragma omp parallel for reduction(+:q)
    for (long i = 0; i < NV; i++) {
        q += clusterWeightInternal[i] - volCommunity[i] * volCommunity[i] / total;
    }

    *currMod =  q / total;

    printf("Current modularity: %f\n", *currMod);

    // Clean up
    free(clusterWeightInternal);
    free(zeta);
    free(volNode);
    free(volCommunity);
    free(isCurrent);
    free(isNext);

    return change;
}

//WARNING: Will overwrite the old cluster vector
//Returns the number of unique clusters
long renumberClustersContiguously(long *C, long size) {
#ifdef PRINT_DETAILED_STATS_
    printf("Within renumberClustersContiguously()\n");
#endif
    double time1 = omp_get_wtime();
    //Count the number of unique communities and internal edges
    map<long, long> clusterLocalMap; //Map each neighbor's cluster to a local number
    map<long, long>::iterator storedAlready;
    long numUniqueClusters = 0;
    
    //Do this loop in serial
    //Will overwrite the old cluster id with the new cluster id
    for(long i=0; i<size; i++) {
        assert(C[i]<size);
        if (C[i] >= 0) { //Only if it is a valid number
            storedAlready = clusterLocalMap.find(C[i]); //Check if it already exists
            if( storedAlready != clusterLocalMap.end() ) {	//Already exists
                C[i] = storedAlready->second; //Renumber the cluster id
            } else {
                clusterLocalMap[C[i]] = numUniqueClusters; //Does not exist, add to the map
                C[i] = numUniqueClusters; //Renumber the cluster id
                numUniqueClusters++; //Increment the number
            }
        }//End of if()
    }//End of for(i)
    time1 = omp_get_wtime() - time1;
#ifdef PRINT_DETAILED_STATS_
    printf("Time to renumber clusters: %lf\n", time1);
#endif
    
    return numUniqueClusters; //Return the number of unique cluster ids
}//End of renumberClustersContiguously()

//WARNING: Will assume that the cluster id have been renumbered contiguously
//Return the total time for building the next level of graph
double buildNextLevelGraphOpt(graph *Gin, graph *Gout, long *C, long numUniqueClusters, int nThreads) {
    
#ifdef PRINT_DETAILED_STATS_
    printf("Within buildNextLevelGraphOpt(): # of unique clusters= %ld\n",numUniqueClusters);
#endif
    if (nThreads < 1)
        omp_set_num_threads(1);
    else
        omp_set_num_threads(nThreads);
    int nT;
#pragma omp parallel
    {
        nT = omp_get_num_threads();
    }
#ifdef PRINT_DETAILED_STATS_
    printf("Actual number of threads: %d (requested: %d)\n", nT, nThreads);
#endif
    long percentange = 80;
    double time1, time2, TotTime=0; //For timing purposes
    double total = 0, totItr = 0;
    //Pointers into the input graph structure:
    long    NV_in        = Gin->numVertices;
    long    NE_in        = Gin->numEdges;
    long    *vtxPtrIn    = Gin->edgeListPtrs;
    edge    *vtxIndIn    = Gin->edgeList;
    
    time1 = omp_get_wtime();
    // Pointers into the output graph structure
    long NV_out = numUniqueClusters;
    long NE_out = 0;
    long *vtxPtrOut = (long *) malloc ((NV_out+1)*sizeof(long)); assert(vtxPtrOut != 0);
    vtxPtrOut[0] = 0; //First location is always a zero
    /* Step 1 : Regroup the node into cluster node */
    map<long,double>** cluPtrIn = (map<long,double>**) malloc (numUniqueClusters*sizeof(map<long,double>*));
    assert(cluPtrIn != 0);
    
#pragma omp parallel for
    for (long i=0; i<numUniqueClusters; i++) {
        cluPtrIn[i] = new map<long,double>();
        (*(cluPtrIn[i]))[i] = 0; //Add for a self loop with zero weight
    }
    
#pragma omp parallel for
    for (long i=1; i<=NV_out; i++)
        vtxPtrOut[i] = 1; //Count self-loops for every vertex
    
    //Create an array of locks for each cluster
    omp_lock_t *nlocks = (omp_lock_t *) malloc (numUniqueClusters * sizeof(omp_lock_t));
    assert(nlocks != 0);
    
#pragma omp parallel for
    for (long i=0; i<numUniqueClusters; i++) {
        omp_init_lock(&nlocks[i]); //Initialize locks
    }
    time2 = omp_get_wtime();
    TotTime += (time2-time1);
    
#ifdef PRINT_DETAILED_STATS_
    printf("Time to initialize: %3.3lf\n", time2-time1);
#endif
    time1 = omp_get_wtime();
    
#pragma omp parallel for
    for (long i=0; i<NV_in; i++) {
        long adj1 = vtxPtrIn[i];
        long adj2 = vtxPtrIn[i+1];
        map<long, double>::iterator localIterator;
        assert(C[i] < numUniqueClusters);
        //Now look for all the neighbors of this cluster
        
        for(long j=adj1; j<adj2; j++) {
            long tail = vtxIndIn[j].tail;
            assert(C[tail] < numUniqueClusters);
            //Add the edge from one endpoint
            if(C[i] >= C[tail]) {
                omp_set_lock(&nlocks[C[i]]);  // Locking the cluster
                localIterator = cluPtrIn[C[i]]->find(C[tail]); //Check if it exists
                if( localIterator != cluPtrIn[C[i]]->end() ) {	//Already exists
                    //				  (*(cluPtrIn[C[i]]))[C[tail]] += (long)vtxIndIn[j].weight;
                    localIterator->second += vtxIndIn[j].weight;
                } else {
                    (*(cluPtrIn[C[i]]))[C[tail]] = vtxIndIn[j].weight; //Add edge i-->j
                    __sync_fetch_and_add(&vtxPtrOut[C[i]+1], 1);
                    if(C[i] > C[tail]) {
                        __sync_fetch_and_add(&NE_out, 1); //Keep track of non-self #edges
                        __sync_fetch_and_add(&vtxPtrOut[C[tail]+1], 1); //Count edge j-->i
                    }
                }
                omp_unset_lock(&nlocks[C[i]]); // Unlocking the cluster
            }//End of if
        }//End of for(j)
    }//End of for(i)
    
    //Prefix sum:
    for(long i=0; i<NV_out; i++) {
        vtxPtrOut[i+1] += vtxPtrOut[i];
    }
    
    time2 = omp_get_wtime();
    TotTime += (time2-time1);
    //printf("These should match: %ld == %ld\n",(2*NE_out + NV_out), vtxPtrOut[NV_out]);
    
#ifdef PRINT_DETAILED_STATS_
    printf("Time to count edges: %3.3lf\n", time2-time1);
#endif
    assert(vtxPtrOut[NV_out] == (NE_out*2+NV_out)); //Sanity check
    time1 = omp_get_wtime();
    
    // Step 3 : build the edge list:
    long numEdges   = vtxPtrOut[NV_out];
    long realEdges  = numEdges - NE_out; //Self-loops appear once, others appear twice
    edge *vtxIndOut = (edge *) malloc (numEdges * sizeof(edge));
    assert (vtxIndOut != 0);
    long *Added = (long *) malloc (NV_out * sizeof(long)); //Keep track of what got added
    assert (Added != 0);
    
#pragma omp parallel for
    for (long i=0; i<NV_out; i++) {
        Added[i] = 0;
    }
    
    //Now add the edges in no particular order
#pragma omp parallel for
    for (long i=0; i<NV_out; i++) {
        long Where;
        map<long, double>::iterator localIterator = cluPtrIn[i]->begin();
        //Now go through the other edges:
        while ( localIterator != cluPtrIn[i]->end()) {
            Where = vtxPtrOut[i] + __sync_fetch_and_add(&Added[i], 1);
            vtxIndOut[Where].head = i; //Head
            vtxIndOut[Where].tail = localIterator->first; //Tail
            vtxIndOut[Where].weight = localIterator->second; //Weight
            if(i != localIterator->first) {
                Where = vtxPtrOut[localIterator->first] + __sync_fetch_and_add(&Added[localIterator->first], 1);
                vtxIndOut[Where].head = localIterator->first;
                vtxIndOut[Where].tail = i; //Tail
                vtxIndOut[Where].weight = localIterator->second; //Weight
            }
            localIterator++;
        }
    }//End of for(i)
    time2 = omp_get_wtime();
    TotTime += (time2-time1);
#ifdef PRINT_DETAILED_STATS_
    printf("Time to build the graph: %3.3lf\n", time2-time1);
    printf("Total time: %3.3lf\n", TotTime);
#endif
    // Set the pointers
    Gout->numVertices  = NV_out;
    Gout->sVertices    = NV_out;
    //Note: Self-loops are represented ONCE, but others appear TWICE
    Gout->numEdges     = realEdges; //Add self loops to the #edges
    Gout->edgeListPtrs = vtxPtrOut;
    Gout->edgeList     = vtxIndOut;
    
    //Clean up
    free(Added);
#pragma omp parallel for
    for (long i=0; i<numUniqueClusters; i++)
        delete cluPtrIn[i];
    free(cluPtrIn);
    
#pragma omp parallel for
    for (long i=0; i<numUniqueClusters; i++) {
        omp_destroy_lock(&nlocks[i]);
    }
    free(nlocks);
    
    return TotTime;
}//End of buildNextLevelGraphOpt()

//WARNING: This will overwrite the original graph data structure to
//         minimize memory footprint
// Return: C_orig will hold the cluster ids for vertices in the original graph
//         Assume C_orig is initialized appropriately
//WARNING: Graph G will be destroyed at the end of this routine
void runMultiPhaseBasic(graph *G, long *C_orig, int numThreads)
{
    double totTimeClustering=0, totTimeBuildingPhase=0, totTimeColoring=0, tmpTime=0;
    int tmpItr=0, totItr = 0;
    long NV = G->numVertices;
    bool change;
    
    /* Step 1: Find communities */
    double currMod = -1;
    long phase = 1;
    
    graph *Gnew; //To build new hierarchical graphs
    long numClusters;
    long *C = (long *) malloc (NV * sizeof(long));
    assert(C != 0);
#pragma omp parallel for
    for (long i=0; i<NV; i++) {
        C[i] = -1;
    }
    
    while(1){
        printf("===============================\n");
        printf("Phase %ld\n", phase);
        printf("===============================\n");
        
        
        change = parallelLouvainMethod(G, C, numThreads, &tmpTime, &tmpItr, &currMod);

        if (!change) {
            printf("No node moved communities\n");
            break;
        }
        
        totTimeClustering += tmpTime;
        totItr += tmpItr;
        
        //Renumber the clusters contiguiously
        numClusters = renumberClustersContiguously(C, G->numVertices);
        printf("Number of unique clusters: %ld\n", numClusters);
        
        //printf("About to update C_orig\n");
        //Keep track of clusters in C_orig
        if(phase == 1) {
#pragma omp parallel for
            for (long i=0; i<NV; i++) {
                C_orig[i] = C[i]; //After the first phase
            }
        } else {
#pragma omp parallel for
            for (long i=0; i<NV; i++) {
                assert(C_orig[i] < G->numVertices);
                if (C_orig[i] >=0)
                    C_orig[i] = C[C_orig[i]]; //Each cluster in a previous phase becomes a vertex
            }
        }
        printf("Done updating C_orig\n");
        
        //Break if too many phases or iterations
        if((phase > 200)||(totItr > 100000)) {
            break;
        }
        
        //Check for modularity gain and build the graph for next phase
        //In case coloring is used, make sure the non-coloring routine is run at least once
        Gnew = (graph *) malloc (sizeof(graph)); assert(Gnew != 0);
        tmpTime =  buildNextLevelGraphOpt(G, Gnew, C, numClusters, numThreads);
        totTimeBuildingPhase += tmpTime;
        //Free up the previous graph
        free(G->edgeListPtrs);
        free(G->edgeList);
        free(G);
        G = Gnew; //Swap the pointers
        G->edgeListPtrs = Gnew->edgeListPtrs;
        G->edgeList = Gnew->edgeList;
        
        //Free up the previous cluster & create new one of a different size
        free(C);
        C = (long *) malloc (numClusters * sizeof(long)); assert(C != 0);
        
#pragma omp parallel for
        for (long i=0; i<numClusters; i++) {
            C[i] = -1;
        }
        phase++; //Increment phase number
        
    } //End of while(1)
    
    printf("********************************************\n");
    printf("*********    Compact Summary   *************\n");
    printf("********************************************\n");
    printf("Number of threads              : %d\n", numThreads);
    printf("Total number of phases         : %ld\n", phase);
    printf("Total number of iterations     : %d\n", totItr);
    printf("Final number of clusters       : %ld\n", numClusters);
    printf("Final modularity               : %lf\n", currMod);
    printf("Total time for clustering      : %lf\n", totTimeClustering);
    printf("Total time for building phases : %lf\n", totTimeBuildingPhase);
    printf("********************************************\n");
    printf("TOTAL TIME                     : %lf\n", (totTimeClustering+totTimeBuildingPhase+totTimeColoring) );
    printf("********************************************\n");
    
    //Clean up:
    free(C);
    if(G != 0) {
        free(G->edgeListPtrs);
        free(G->edgeList);
        free(G);
    }
}//End of runMultiPhaseLouvainAlgorithm()



void parse_graph(graph * G, char *fileName) {
    int nthreads = 0;
#pragma omp parallel
    {
        nthreads = omp_get_num_threads();
    }
    printf("parse_graph: Number of threads: %d\n ", nthreads);
    
    long   NV=0,  NE=0;
    string myDelimiter(" "), myDelimiter2("\t"), oneWord; //Delimiter is a blank space
    char comment;
    
    double time1, time2;
    
    unsigned long u,v;
    
    FILE *file;
    file = fopen(fileName, "r");
    while (fscanf(file, "%lu %lu", &u, &v) == 2)
    {
        NE++;

        NV = (NV > u) ? (NV > v) ? NV : v : (u > v) ? u : v;
    }
    fclose(file);
    NV++;
    
    printf("|V|= %ld, |E|= %ld \n", NV, NE);
    printf("Weights will read from the file.\n");
    /*---------------------------------------------------------------------*/
    /* Read edge list: a U V W                                             */
    /*---------------------------------------------------------------------*/
    edge *tmpEdgeList = (edge *) malloc( NE * sizeof(edge)); //Every edge stored ONCE
    assert( tmpEdgeList != NULL);
    long Si, Ti;
    
    map<long, long> clusterLocalMap; //Renumber vertices contiguously from zero
    map<long, long>::iterator storedAlready;
    long numUniqueVertices = 0;
    
    //Parse the first edge already read from the file and stored in oneLine
    long i=0;
    double wt = 1.0;

    file = fopen(fileName, "r");
    while (fscanf(file, "%ld %ld", &Si, &Ti) == 2)
    {
        storedAlready = clusterLocalMap.find(Si); //Check if it already exists
        if( storedAlready != clusterLocalMap.end() ) {	//Already exists
            Si = storedAlready->second; //Renumber the cluster id
        } else {
            clusterLocalMap[Si] = numUniqueVertices; //Does not exist, add to the map
            Si = numUniqueVertices; //Renumber the vertex id
            numUniqueVertices++; //Increment the number
        }
        
        storedAlready = clusterLocalMap.find(Ti); //Check if it already exists
        if( storedAlready != clusterLocalMap.end() ) {	//Already exists
            Ti = storedAlready->second; //Renumber the cluster id
        } else {
            clusterLocalMap[Ti] = numUniqueVertices; //Does not exist, add to the map
            Ti = numUniqueVertices; //Renumber the vertex id
            numUniqueVertices++; //Increment the number
        }
        tmpEdgeList[i].head   = Si;  //The S index
        tmpEdgeList[i].tail   = Ti;  //The T index: One-based indexing
        tmpEdgeList[i].weight = wt;     //default weight of one
        //cout<<" Adding edge ("<<Si<<", "<<Ti<<")\n";
        i++;
    }
    fclose(file);

    time2 = omp_get_wtime();
    printf("Done reading from file: NE= %ld. Time= %lf\n", NE, time2-time1);
    printf("Number of unique vertices: %ld \n", numUniqueVertices);
    
    NV = numUniqueVertices;
    ///////////
    time1 = omp_get_wtime();
    long *edgeListPtr = (long *)  malloc((NV+1) * sizeof(long));
    assert(edgeListPtr != NULL);
    edge *edgeList = (edge *) malloc( 2*NE * sizeof(edge)); //Every edge stored twice
    assert( edgeList != NULL);
    time2 = omp_get_wtime();
    printf("Time for allocating memory for storing graph = %lf\n", time2 - time1);
#pragma omp parallel for
    for (long i=0; i <= NV; i++)
        edgeListPtr[i] = 0; //For first touch purposes
    
    //////Build the EdgeListPtr Array: Cumulative addition
    time1 = omp_get_wtime();
#pragma omp parallel for
    for(long i=0; i<NE; i++) {
        __sync_fetch_and_add(&edgeListPtr[tmpEdgeList[i].head+1], 1); //Leave 0th position intact
        __sync_fetch_and_add(&edgeListPtr[tmpEdgeList[i].tail+1], 1);
    }
    for (long i=0; i<NV; i++) {
        edgeListPtr[i+1] += edgeListPtr[i]; //Prefix Sum:
    }
    //The last element of Cumulative will hold the total number of characters
    time2 = omp_get_wtime();
    printf("Done cumulative addition for edgeListPtrs:  %9.6lf sec.\n", time2 - time1);
    printf("Sanity Check: 2|E| = %ld, edgeListPtr[NV]= %ld\n", NE*2, edgeListPtr[NV]);
    printf("*********** (%ld)\n", NV);
    
    printf("About to build edgeList...\n");
    time1 = omp_get_wtime();
    //Keep track of how many edges have been added for a vertex:
    long  *added  = (long *)  malloc( NV  * sizeof(long)); assert( added != NULL);
#pragma omp parallel for
    for (long i = 0; i < NV; i++)
        added[i] = 0;
    printf("...\n");
    //Build the edgeList from edgeListTmp:
#pragma omp parallel for
    for(long i=0; i<NE; i++) {
        long head      = tmpEdgeList[i].head;
        long tail      = tmpEdgeList[i].tail;
        double weight  = tmpEdgeList[i].weight;
        
        long Where = edgeListPtr[head] + __sync_fetch_and_add(&added[head], 1);
        edgeList[Where].head = head;
        edgeList[Where].tail = tail;
        edgeList[Where].weight = weight;
        //Now add the counter-edge:
        Where = edgeListPtr[tail] + __sync_fetch_and_add(&added[tail], 1);
        edgeList[Where].head = tail;
        edgeList[Where].tail = head;
        edgeList[Where].weight = weight;    
    }
    time2 = omp_get_wtime();
    printf("Time for building edgeList = %lf\n", time2 - time1);
    
    /////Store the vertex ids in a file////////
    // char filename2[256];
    // sprintf(filename2,"%s_vertexMap.txt", fileName);
    // printf("Writing vertex map (new id -- old id) in file: %s\n", filename2);
    // FILE *fout;
    // fout = fopen(filename2, "w");
    // if (!fout) {
    //     printf("Could not open the file \n");
    //     exit(1);
    // }
    //Write the edges (lower triangle only):
    // storedAlready = clusterLocalMap.begin();
    // while (storedAlready != clusterLocalMap.end()) {
    //     fprintf(fout, "%ld %ld\n", storedAlready->second, storedAlready->first);
    //     storedAlready++;
    // }
    // fclose(fout);
    // printf("Vertex map has been stored in file: %s\n",filename2);
    
    G->sVertices    = NV;
    G->numVertices  = NV;
    G->numEdges     = NE;
    G->edgeListPtrs = edgeListPtr;
    G->edgeList     = edgeList;
    
    //Clean up
    free(tmpEdgeList);
    free(added);
}//End of parse_graph()

void displayGraphCharacteristics(graph *G) {
    printf("Within displayGraphCharacteristics()\n");
    long    sum = 0, sum_sq = 0;
    double  average, avg_sq, variance, std_dev;
    long    maxDegree = 0;
    long    isolated  = 0;
    long    degreeOne = 0;
    long    NS        = G->sVertices;
    long    NV        = G->numVertices;
    long    NT        = NV - NS;
    long    NE        = G->numEdges;
    long    *vtxPtr   = G->edgeListPtrs;
    long    tNV       = NV; //Number of vertices
    
    if ( (NS == 0)||(NS == NV) ) {  //Nonbiparite graph
        for (long i = 0; i < NV; i++) {
            long degree = vtxPtr[i+1] - vtxPtr[i];
            sum_sq += degree*degree;
            sum    += degree;
            if (degree > maxDegree)
                maxDegree = degree;
            if ( degree == 0 )
                isolated++;
            if ( degree == 1 )
                degreeOne++;
        }
        average  = (double) sum / tNV;
        avg_sq   = (double) sum_sq / tNV;
        variance = avg_sq - (average*average);
        std_dev  = sqrt(variance);
        
        printf("*******************************************\n");
        printf("General Graph: Characteristics :\n");
        printf("*******************************************\n");
        printf("Number of vertices   :  %ld\n", NV);
        printf("Number of edges      :  %ld\n", NE);
        printf("Maximum out-degree is:  %ld\n", maxDegree);
        printf("Average out-degree is:  %lf\n",average);
        printf("Expected value of X^2:  %lf\n",avg_sq);
        printf("Variance is          :  %lf\n",variance);
        printf("Standard deviation   :  %lf\n",std_dev);
        printf("Isolated vertices    :  %ld (%3.2lf%%)\n", isolated, ((double)isolated/tNV)*100);
        printf("Degree-one vertices  :  %ld (%3.2lf%%)\n", degreeOne, ((double)degreeOne/tNV)*100);
        printf("Density              :  %lf%%\n",((double)NE/(NV*NV))*100);
        printf("*******************************************\n");
        
    }//End of nonbipartite graph
    else { //Bipartite graph
        
        //Compute characterisitcs from S side:
        for (long i = 0; i < NS; i++) {
            long degree = vtxPtr[i+1] - vtxPtr[i];
            sum_sq += degree*degree;
            sum    += degree;
            if (degree > maxDegree)
                maxDegree = degree;
            if ( degree == 0 )
                isolated++;
            if ( degree == 1 )
                degreeOne++;
        }
        average  = (double) sum / NS;
        avg_sq   = (double) sum_sq / NS;
        variance = avg_sq - (average*average);
        std_dev  = sqrt(variance);
        
        printf("*******************************************\n");
        printf("Bipartite Graph: Characteristics of S:\n");
        printf("*******************************************\n");
        printf("Number of S vertices :  %ld\n", NS);
        printf("Number of T vertices :  %ld\n", NT);
        printf("Number of edges      :  %ld\n", NE);
        printf("Maximum out-degree is:  %ld\n", maxDegree);
        printf("Average out-degree is:  %lf\n",average);
        printf("Expected value of X^2:  %lf\n",avg_sq);
        printf("Variance is          :  %lf\n",variance);
        printf("Standard deviation   :  %lf\n",std_dev);
        printf("Isolated (S)vertices :  %ld (%3.2lf%%)\n", isolated, ((double)isolated/NS)*100);
        printf("Degree-one vertices  :  %ld (%3.2lf%%)\n", degreeOne, ((double)degreeOne/tNV)*100);
        printf("Density              :  %lf%%\n",((double)NE/(NS*NS))*100);
        printf("*******************************************\n");
        
        sum = 0;
        sum_sq = 0;
        maxDegree = 0;
        isolated  = 0;
        //Compute characterisitcs from T side:
        for (long i = NS; i < NV; i++) {
            long degree = vtxPtr[i+1] - vtxPtr[i];
            sum_sq += degree*degree;
            sum    += degree;
            if (degree > maxDegree)
                maxDegree = degree;
            if ( degree == 0 )
                isolated++;
            if ( degree == 1 )
                degreeOne++;
        }
        
        average  = (double) sum / NT;
        avg_sq   = (double) sum_sq / NT;
        variance = avg_sq - (average*average);
        std_dev  = sqrt(variance);
        
        printf("Bipartite Graph: Characteristics of T:\n");
        printf("*******************************************\n");
        printf("Number of T vertices :  %ld\n", NT);
        printf("Number of S vertices :  %ld\n", NS);
        printf("Number of edges      :  %ld\n", NE);
        printf("Maximum out-degree is:  %ld\n", maxDegree);
        printf("Average out-degree is:  %lf\n",average);
        printf("Expected value of X^2:  %lf\n",avg_sq);
        printf("Variance is          :  %lf\n",variance);
        printf("Standard deviation   :  %lf\n",std_dev);
        printf("Isolated (T)vertices :  %ld (%3.2lf%%)\n", isolated, ((double)isolated/NT)*100);
        printf("Degree-one vertices  :  %ld (%3.2lf%%)\n", degreeOne, ((double)degreeOne/tNV)*100);
        printf("Density              :  %lf%%\n",((double)NE/(NT*NT))*100);
        printf("*******************************************\n");
    }//End of bipartite graph
}

void duplicateGivenGraph(graph *Gin, graph *Gout) {
    long    NV        = Gin->numVertices;
    long    NS        = Gin->sVertices;
    long    NE        = Gin->numEdges;
    long    *vtxPtr   = Gin->edgeListPtrs;
    edge    *vtxInd   = Gin->edgeList;
#ifdef PRINT_DETAILED_STATS_
    printf("|V|= %ld, |E|= %ld \n", NV, NE);
#endif
    double time1 = omp_get_wtime();
    long *edgeListPtr = (long *)  malloc((NV+1) * sizeof(long));
    assert(edgeListPtr != NULL);
#pragma omp parallel for
    for (long i=0; i<=NV; i++) {
        edgeListPtr[i] = vtxPtr[i]; //Prefix Sum
    }
    
    //WARNING: There is a bug in edge counting when self-loops exist
    edge *edgeList = (edge *) malloc( 2*NE * sizeof(edge));
    assert( edgeList != NULL);
#pragma omp parallel for
    for (long i=0; i<NV; i++) {
        for (long j=vtxPtr[i]; j<vtxPtr[i+1]; j++) {
            edgeList[j].head = vtxInd[j].head;
            edgeList[j].tail = vtxInd[j].tail;
            edgeList[j].weight = vtxInd[j].weight;
        }
    }
    
    //The last element of Cumulative will hold the total number of characters
    double time2 = omp_get_wtime();
#ifdef PRINT_DETAILED_STATS_
    printf("Done duplicating the graph:  %9.6lf sec.\n", time2 - time1);
#endif
    Gout->sVertices    = NS;
    Gout->numVertices  = NV;
    Gout->numEdges     = NE;
    Gout->edgeListPtrs = edgeListPtr;
    Gout->edgeList     = edgeList;
} //End of duplicateGivenGraph()

int main(int argc, char** argv) {
    
    int nT = 1; //Default is one thread
#pragma omp parallel
    {
        nT = omp_get_num_threads();
    }
    
    if (argc > 2) {
        nT = std::stoi(argv[2]);
    }
    
    // File Loading
    double time1, time2;
    graph* G = (graph *) malloc (sizeof(graph));
    

    char *inFile = argv[1];
    parse_graph(G, inFile);
    
    displayGraphCharacteristics(G);
    
    
    // Datastructures to store clustering information
    long NV = G->numVertices;
    long *C_orig = (long *) malloc (NV * sizeof(long)); assert(C_orig != 0);
    

#pragma omp parallel for
    for (long i=0; i<NV; i++) {
        C_orig[i] = -1;
    }
    runMultiPhaseBasic(G, C_orig, nT);
    
    
    //Check if cluster ids need to be written to a file:
    if(argc > 2) {
        char outFile[256];
        sprintf(outFile,"%s_clustInfo", argv[2]);
        printf("Cluster information will be stored in file: %s\n", outFile);
        FILE* out = fopen(outFile,"w");
        for(long i = 0; i<NV;i++) {
            fprintf(out,"%ld\n",C_orig[i]);
        }
        fclose(out);
    }
    
    free(C_orig);
    
    return 0;
}
