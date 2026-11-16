# Goal of this script
We consider a simple wire cut, as explained in Ref.  [[1]](https://doi.org/10.1103/PhysRevLett.125.150504). The original circuit is cut into two fragments with names _upstream_ and _downstream_. 
In the upstream fragment, we have measurements endpoints; in the downstream fragment, we have state preparation endpoints. 

The operators we need to measure are {X,Y,Z,I}, each bringing two eigenstates. Since Tr(Zρ) = P₀ - P₁ and Tr(Iρ) = P₀ + P₁, we only need to measure three observables {X,Z,Y} and use the eigenstates of Z for I. 
Therefore, we benchmark the template compilation with just 2 circuits (the two fragments) and 9 mp-bindings against the original 9 compilations.

# Results
We prove that template compilation let us compile the circuit once, and differentiate the circuits (the number of circuits is exponential in the number of cuts) in the binding phase, which requires a fixed and negligible amount of time for each binding.

We argue that the template can be kept during the pulse optimization as well, but we are no experts on it, so we stop at the routing phase by arbitrarily using line connectivity.

## Required dependencies
1. Python: we are unsure which is the lowest compatible version. We used 3.12.12.
2. Qiskit: we are unsure which is the lowest compatible version. We used 2.6.2.
3. Not Windows: the precision of ```process_time()``` decreases from microseconds to milliseconds on Windows https://github.com/python/cpython/issues/135304. We used Linux. For Windows users, we suggest to change the clock to ```perf_counter()``` at line 63, although it is just a global clock which accounts sleep times too; this should affect these results in a negligible way only.

## References

[1] T. Peng et al. “Simulating Large Quantum Circuits on a Small Quantum Computer”. In: Physical Review
Letters 125 (2020). doi: [10.1103/physrevlett.125.150504](https://doi.org/10.1103/PhysRevLett.125.150504)


