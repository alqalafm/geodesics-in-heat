# Geodesics in Heat

CS450 term project. We implement the heat method from "Geodesics in Heat" (Crane, Weischedel, Wardetzky 2013) in the learnply2 code from the homework.

## Build

```
mkdir build
cd build
cmake ..
make
```

Eigen is in the eigen folder so you don't need to install it.

## Run

```
./learnply2 ../models/bunny.ply
./learnply2 --t 4 ../models/feline.ply
```

--t sets m in t = m*h^2. The default is 1.

Hold Alt and click a vertex to set the source. Alt+Shift+click adds another source. [ and ] change m. Keys 1-4 change the display mode like in the homework.

## TODO

compute_gradient, compute_divergence and solve_poisson in heat_geodesic.cpp are still empty.
