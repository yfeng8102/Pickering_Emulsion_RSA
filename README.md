# README

This repository contains code and resources for the random sequential adsorption process of solid particles onto Pickering emulsion. Please find detailed information below.

# Requirements

+ Python 3.12
+ NumPy
+ SciPy
+ Matplotlib
+ pandas

# Contents

+ libs: Contains libraries and modules used in the project.
+ capsule: Contains code related to capsule-shaped particles.
  + `rsa_cap_mono_inf.py`: Script for monodisperse capsule-shaped particles with an infinite particle concentration (particle size distribution does not change and remain the initial one).
  + `rsa_cap_poly_inf.py`: Script for polydisperse capsule-shaped particles with an infinite particle concentration.
  + `rsa_cap_poly.py`: Script for polydisperse capsule-shaped particles with a finite particle concentration controlled by particle-droplet mass ratio $m_\mathrm{p}/m_\mathrm{d}$ (particle size distribution changes as adsorption process goes).
+ sphere: Contains code related to sphere-shaped particles.
  + `rsa_sph_mono_inf.py`: Script for monodisperse sphere-shaped particles with an infinite particle concentration.
  + `rsa_sph_poly_inf.py`: Script for polydisperse sphere-shaped particles with an infinite particle concentration.
  + `rsa_sph_poly.py`: Script for polydisperse sphere-shaped particles with a finite particle concentration controlled by particle-droplet mass ratio $m_\mathrm{p}/m_\mathrm{d}$.
  + `rsa_sph_voxel_inf.py`: Script for voxel method of sphere-shaped particles with an infinite particle concentration. This should be run after `rsa_sph_poly_inf.py` to generate the corresponding jamming state results.
  + `rsa_sph_voxel.py`: Script for voxel method of sphere-shaped particles with a finite particle concentration. This should be run after `rsa_sph_poly.py` to generate the corresponding jamming state results.

# Usage

Run with command:

```
python xxxxxx.py
```

Replace `xxxxxx.py` with the desired script name and replace `case_name` inside `xxxxxx.py` with the name of folder containing the `config.ini` file.
