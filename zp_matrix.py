import galois
import numpy as np

def unique_solution_mod_p( mat, p ):
    Zp = galois.GF( p )
    m = Zp( mat )

    dim = len( m[0] )-1
    print('vars: ',dim)
    r = m.row_reduce()
    rank = np.sum(np.any(r != 0, axis=1))
    print('rank: ', rank )
    if dim != rank:
        return None
    solution = r[:dim,-1].tolist()
    return solution

glgs = [[2,0,0,1,0,738],
        [1,0,1,0,1,474],
        [1,0,2,0,0,666],
        [2,2,0,0,0,336],
        [1,1,0,0,0,168],
        [2,1,1,0,0,265]]
p = 1013

print( unique_solution_mod_p( glgs, p ) )