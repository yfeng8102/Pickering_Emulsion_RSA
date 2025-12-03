import configparser
import logging
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import libs.lib_packing_density as lpd

# this is to estimate the packing density of sperical particles on a sperical surface
# version 2
# based on version
# this is to consider the effect of curvature of the droplet
# as well as the contact angle
# here we consider the monodisperse particles
# the droplet is a sphere
# the particles are spheres
# modify it so that only store attached particles
# version 3
# beased on V2
# this is the one consider the above mentioned 
# version 4
# based on V3
# this is to use array and vec version for collision check
# should use this cuase it is much faster
# version 5
# based on V4
# add polydisperse particles
# use normal distribution first
# version 6
# based on V5
# add configparser to read data
# version 7
# based on V6
# further improve the performance by reducing the size of arrays
# version 8
# based on V7
# use KD-tree to check the collision
# this is to improve the performance
# the attached particles are stored in KD-tree
# change to use Np to control
# version 9
# based on V8
# this is to use batch method, rather than create partices always
# use numpy.ibatch to create the particles
# this still assume the particles always follow the initial distribution
# based on version 9
# this is to use new sampling method
# the new sampling method is modified by modify the lpd to v5
# version 22
# based on version 21
# use batch to generate particles
# version 23
# based on version 22
# for mono disperse particles
# version 23
# for monodisperse particles
# for capsule attach to sphere
# add coverage
# version 22
# polidisperse particles
# use lp to control the distribution of particles
# version 33
# this is to specity Np directly
# version 42
# based on version 33
# this is to use lpd_v6
# this use rng to control the random seed
# use mpbymd to control particle concentration


code_version = "rsa_cap_poly.py"
case_name = "cap_poly_001"

current_dir = os.path.dirname(os.path.abspath(__file__))
case_loc = os.path.join(current_dir, "..", "testing_cases", case_name)

print(f"Case name: {case_name}")

#if not os.path.exists(case_loc):
#    os.makedirs(case_loc)

# logfile
logging.basicConfig(
    filename=os.path.join(case_loc, "parameters.log"),  # Log file name
    filemode="a",           # "a" for append mode
    level=logging.INFO,     # Set logging level
    format="%(message)s",   # Log format
)

# config file
config = configparser.ConfigParser()
config.read(os.path.join(case_loc, "config.ini"))

#print(config.sections())
# test number
N_start = config.getint("CONFIG", "N_start")
N_end = config.getint("CONFIG", "N_end") # the number of tests
print(f"N_start: {N_start}, N_end: {N_end}")
# particle size and droplet size
# normal distribution
distribution = config.get("CONFIG", "distribution") # "normal" or "uniform"
mu = config.getfloat("CONFIG", "mu")        # mean
CV = config.getfloat("CONFIG", "CV")        # coefficient of variation
sigma = mu * CV # standard deviation

# log normal distribution parameters
mu_ln = np.log((mu**2)/(np.sqrt(sigma**2 + mu**2)))
sigma_ln = np.sqrt(np.log(1 + (sigma**2 / mu**2))) 

#
lp = mu        # length of the particle
lpbydp = config.getfloat("CONFIG", "lpbydp")   # particle aspect ratio
dp = lp / lpbydp
rp = dp / 2.0
# droplet size
#rd = config.getfloat("CONFIG", "rd")
#rdbylp = rd / lp
if config.has_option('CONFIG', 'rd'):
    print("Using rd from config file")
    rd = config.getfloat('CONFIG', 'rd')
    rdbylp = rd / lp
else:
    rdbylp = config.getfloat('CONFIG', 'rdbylp')
    rd = rdbylp * lp

# contact angle
ang_contact_deg = config.getfloat("CONFIG", "ang_contact_deg")
ang_contact = np.radians(ang_contact_deg)

T = config.getfloat("CONFIG", "T")
viscosity = config.getfloat("CONFIG", "viscosity")
droplet_volume_fraction = config.getfloat("CONFIG", "droplet_volume_fraction")
# calculate sampling volume
V = 4.0/3.0 * np.pi * rd**3 / droplet_volume_fraction
rhopbyrhod = config.getfloat("CONFIG", "rhopbyrhod")

# SpbySd = 1/2 * Np * rp^2 / rd^2
Ne = int(config.getfloat("CONFIG", "Ne"))

mpbymd = config.getfloat("CONFIG", "mpbymd")

if distribution == "normal":
    m2 = mu**2 + sigma**2 
    m3 = mu**3 + 3*mu*sigma**2
elif distribution == "lognormal":
    m2 = np.exp(2.0 * mu_ln + 2.0**2 * sigma_ln**2 / 2.0) 
    m3 = np.exp(3.0 * mu_ln + 3.0**2 * sigma_ln**2 / 2.0)


Vd = 4.0/3.0 * np.pi * rd**3
Vp = 4.0/3.0 * np.pi * (3 * m3 / (16 * lpbydp**2) - m3/(16 * lpbydp**3))
Np = int(np.ceil(mpbymd / rhopbyrhod * Vd / Vp))

Sd = 4.0 * np.pi * rd**2
Sp = np.pi * m2 / lpbydp**2
mpbymd = Np * rhopbyrhod * Vp / Vd
SpbySd = Np * Sp / Sd

Ne_sub = config.getint("CONFIG", "Ne_sub")

N_loop = int(np.ceil(Np / Ne_sub))

N_loop_start = config.getint("CONFIG", "N_loop_start")



# write_dict
write_dict = {
    "code_version": code_version,
    "case_name": case_name,
    "N_start": N_start,
    "N_end": N_end,
    "distribution": distribution,
    "mu": mu,
    "CV": CV,
    "sigma": sigma,
    "mu_ln": mu_ln,
    "sigma_ln": sigma_ln,
    "m2": m2,
    "m3": m3,
    "lp": lp,
    "lpbydp": lpbydp,
    "dp": dp,
    "rdbylp": rdbylp,
    "rp": rp,
    "rd": rd,
    "ang_contact_deg": ang_contact_deg,
    "ang_contact": ang_contact,
    "T": T,
    "viscosity": viscosity,
    "droplet_volume_fraction": droplet_volume_fraction,
    "V": V,
    "rhopbyrhod": rhopbyrhod,
    "SpbySd": SpbySd,
    "mpbymd": mpbymd,
    "Ne": Ne,
    "Np": Np,
    "Ne_sub": Ne_sub,
    "N_loop_start": N_loop_start,
}

# write the parameters to the log file
lpd.write_log(write_dict, logging)

# make dir
data_loc = os.path.join(case_loc, "data")
if not os.path.exists(data_loc):
    os.makedirs(data_loc)
# make dir store initial particles
particles_init_loc = os.path.join(case_loc, "particles_init")
if not os.path.exists(particles_init_loc):
    os.makedirs(particles_init_loc)
# make dir store particles left
particles_left_loc = os.path.join(case_loc, "particles_left")
if not os.path.exists(particles_left_loc):
    os.makedirs(particles_left_loc)


# the loop for the tests
for i in range(int(N_start), int(1+N_end)):
    # perform N_test times
    print(f"\rTest No. {i}", end="", flush=True)
    # data initialization
    start_time = time.time()
    suffix = str(i).zfill(3)

    # generate rng
    rng = np.random.default_rng(seed=i)

    # set early exit flag
    early_exit = False

    # initialize the attached particles
    # the attached particles are stored in the array of N*10
    # x1, y1, z1, x2, y2, z2, rp, lp, idx, idx_size
    particles_attached = np.empty((0, 10))

    # generate particles
    particles_size, fencs_orig = lpd.generate_particles_size_cap_sph_poly_compact_pt(rng, Np, distribution, mu, sigma, lpbydp, rd, ang_contact, T, viscosity, V)
    fencs = fencs_orig.copy()

    p_name = os.path.join(particles_init_loc,f"particles_size_init_no_"+suffix)
    np.savez_compressed(p_name, lps_init=particles_size[:, 0])


    # the first particle
    new_idx = rng.choice(len(fencs), size=1, p=fencs/np.sum(fencs))[0]
    new_particle_size = particles_size[new_idx]
    new_particle = lpd.generate_one_capsule_particle_pt(rng, new_particle_size[0], new_particle_size[1], new_particle_size[2], 1, new_particle_size[3])

    particles_attached = np.vstack((particles_attached, new_particle))

    particles_size = np.delete(particles_size, new_idx, axis=0)
    fencs = np.delete(fencs, new_idx, axis=0)

    for j in range(2, Ne_sub*N_loop_start+1):
        new_idx = rng.choice(len(fencs), size=1, p=fencs/np.sum(fencs))[0]
        new_particle_size = particles_size[new_idx]
        new_particle = lpd.generate_one_capsule_particle_pt(rng, new_particle_size[0], new_particle_size[1], new_particle_size[2], j, new_particle_size[3])


        ifOverlap = lpd.check_if_a_capsule_overlaps_with_many_capsules(new_particle[0:3], new_particle[3:6], new_particle[6], particles_attached[:, 0:3], particles_attached[:, 3:6], particles_attached[:, 6])

        if not ifOverlap:
            particles_attached = np.vstack((particles_attached, new_particle))
            particles_size = np.delete(particles_size, new_idx, axis=0)
            fencs = np.delete(fencs, new_idx, axis=0)

            # check if the particles_size is empty
            if len(particles_size) == 0:
                # if empty, break the loop
                early_exit = True
                break

    N_checked = Ne_sub*N_loop_start
    while N_checked < Ne and early_exit is False:
        new_idxes = rng.choice(len(fencs), size=Ne_sub, p=fencs/np.sum(fencs))

        particles = lpd.generate_capsule_particles_pt(rng, particles_size[new_idxes, 0], particles_size[new_idxes, 1], particles_size[new_idxes, 2], N_checked, particles_size[new_idxes, 3], new_idxes)

        attached_centers = (particles_attached[:, :3] + particles_attached[:, 3:6]) / 2.0
        new_centers = (particles[:, :3] + particles[:, 3:6]) / 2.0
        
        lp_max_attached = np.max(particles_attached[:, 7])
        search_radii = (lp_max_attached + particles[:, 7]) / 2.0
        # use particle center to 构建 KD-Tree 来加速查询
        tree = cKDTree(attached_centers)
        # check all posssible attached particles
        possible_indices = tree.query_ball_point(new_centers, r=search_radii)

        #keep_mask = np.ones(len(new_centers), dtype=bool)  # 先假设所有 a 都符合条件

        # only keep the first one
        possible_attached_indices = []

        for idx_new, indices in enumerate(possible_indices):
            if len(indices) > 0:  # 只处理有可能重叠的点
                ifOverlap = lpd.check_if_a_capsule_overlaps_with_many_capsules(particles[idx_new, 0:3], particles[idx_new, 3:6], particles[idx_new, 6], particles_attached[indices, 0:3], particles_attached[indices, 3:6], particles_attached[indices, 6])

                if not ifOverlap:  # 如果存在任何重叠
                    #keep_mask[idx_new] = False  # 标记为不符合条件
                    possible_attached_indices.append(idx_new)
                    break

        # 4. **筛选符合条件的 a**
        #possible_attached_indices = np.where(keep_mask)[0]

        # only keep the first one
        if len(possible_attached_indices) > 0:
            idx_att = possible_attached_indices[0]
            particles_attached = np.vstack((particles_attached, particles[idx_att, :10]))

            idx_delete = particles[idx_att, 10].astype(int)
            particles_size = np.delete(particles_size, idx_delete, axis=0)
            fencs = np.delete(fencs, idx_delete, axis=0)
            N_checked = N_checked + idx_att + 1

            if len(particles_size) == 0:
                # if empty, break the loop
                early_exit = True
                break
        else:
            N_checked = N_checked + Ne_sub
                                
    # time only for calculation, ignore the data storage
    end_time = time.time()
    # store the data
    p_name = os.path.join(particles_left_loc, f"particles_size_left_no_"+suffix)
    np.savez_compressed(p_name, lps_left=particles_size[:, 0])

    # df for attached particles
    df = pd.DataFrame(columns=["No.", "x1", "y1", "z1", "x2", "y2", "z2", "rp", "lp", "ldp", "N_attached", "Coverage", "t"])

    N_attached = len(particles_attached)
    N_att = np.arange(1, N_attached+1, 1, dtype=int)
    rps = particles_attached[:, 6]
    lps = particles_attached[:, 7]

    ldps = lpd.calc_ldps(rps, ang_contact, rd)
    coverage = lpd.calc_coverage_of_capsule_particles(rd, lps, rps, ang_contact)
    cov = np.cumsum(coverage)
    #
    # calculate physical time
    fencs_t = fencs_orig.copy()
    t = np.zeros(N_attached)
    t[0] = lpd.calc_interval_of_quiescence_dN_rng(rng, np.sum(fencs_t), 1)
    mask = np.ones(len(fencs_orig), dtype=bool)

    for idx in range(1, N_attached):
        # calculate the time
        dN = int(particles_attached[idx, 8] - particles_attached[idx-1, 8])
        # get the idx for attached particles
        idx_att = int(particles_attached[idx-1, 9])
        mask[idx_att] = False
        fencs_t = np.where(mask, fencs_orig, 0)
        t[idx] = t[idx-1] + lpd.calc_interval_of_quiescence_dN_rng(rng, np.sum(fencs_t), dN)

    df = pd.DataFrame({
                        "No.": particles_attached[:, 8], 
                        "x1": particles_attached[:, 0], 
                        "y1": particles_attached[:, 1],
                        "z1": particles_attached[:, 2],
                        "x2": particles_attached[:, 3], 
                        "y2": particles_attached[:, 4],
                        "z2": particles_attached[:, 5],
                        "rp": particles_attached[:, 6],
                        "lp": particles_attached[:, 7],
                        "ldp": ldps,
                        "N_attached": N_att,
                        "Coverage": cov,
                        "t": t,
                    })

    df_loc = os.path.join(data_loc, f"data_no_"+suffix+".csv")
    df.to_csv(df_loc, index=False)

    # Log each parameter on a separate line
    logging.info(f"#############################################")
    logging.info(f"Test No = {i}")
    logging.info(f"N_attached = {N_attached}")
    logging.info(f"Coverage = {cov[-1]}")
    logging.info(f"N_checked = {N_checked}")
    logging.info(f"Time elapsed = {end_time - start_time}")
    