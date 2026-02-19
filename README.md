# Parallel Louvain Algorithms with Convergence Guarantee

Here we explain how to compile the codes.

This code was tested using Linux.

- louvain_d2cc.cpp is the distance-2 community coloring based approach (D2CC)
- louvain_just_2_improv.cpp is Grappolo and the two improvements, incremental gain and pull-push (named Grappolo++)
- louvain_versioning.cpp is community versioning algorithm (VLM)
  
Compilation
-----------

Directly Compiling Code:

    g++ {alg}.cpp -o {alg} -O3 -fopenmp -D_GNU_SOURCE

Running the Code:

    ./{exe} <path_to_dataset> <optional: output_file>

Dataset format:
    u1 v1
    u2 v1
    u2 v2

Example dataset:
    0 1
    0 2
    1 2
    1 3

Output format (node id followed by community id):
    u1 c1
    u2 c2
    u3 c3
    u4 c4

Example output:
    0 0
    1 1
    2 0
    3 1


Please cite the paper if you use the code
-----------
```
@inproceedings{Niu26,
author={Niu, Jason and Ozkaya, Yusuf and Sarıyüce, Ahmet Erdem and Catalyurek, Umit},
title = {Parallel Louvain Algorithms with Convergence Guarantee},
year = {2026},
doi = {},
booktitle = {Proceedings of the 40th IEEE International Parallel & Distributed Processing Symposium (IPDPS)}
}
```
