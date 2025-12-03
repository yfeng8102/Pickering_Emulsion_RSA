import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import configparser
import logging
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
# version 10
# based on V8
# this is to use the limited particle number
# after generating a particles it is always attached
# use SpbySd to control the number of particles
# use Np to control the number of try
# make it simple
# version 11
# based on V10
# this use the batch method
# version 31
# based on V11
# this is introduce physical time
# version 33
# based on V31
# this specify Np directly
# version 41
# based on v33
# this is to specify the seeds for random number
# use rng to specify the random number generator
# version 42
# based on v41
# this is to use mpbymd to specify the particle concentration



code_version = "rsa_sph_poly.py"
case_name = "sph_poly_001"

current_dir = os.path.dirname(os.path.abspath(__file__))
case_loc = os.path.join(current_dir, "..", "testing_cases", case_name)

print(f"case_name: {case_name}")

if not os.path.exists(case_loc):
    os.makedirs(case_loc)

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

if distribution == "normal":
    rp_sq = mu**2 + sigma**2 
    rp_cb = mu**3 + 3*mu*sigma**2
elif distribution == "lognormal":
    rp_sq = np.exp(2.0 * mu_ln + 2.0**2 * sigma_ln**2 / 2.0) 
    rp_cb = np.exp(3.0 * mu_ln + 3.0**2 * sigma_ln**2 / 2.0) 

# droplet size
rdbyrp = config.getfloat("CONFIG", "rdbyrp")
rd = mu * rdbyrp

# contact angle
ang_contact_deg = config.getfloat("CONFIG", "ang_contact_deg")
ang_contact = np.radians(ang_contact_deg)

T = config.getfloat("CONFIG", "T")
viscosity = config.getfloat("CONFIG", "viscosity")
droplet_volume_fraction = config.getfloat("CONFIG", "droplet_volume_fraction")
# calculate sampling volume
V = 4.0/3.0 * np.pi * rd**3 / droplet_volume_fraction
rhopbyrhod = config.getfloat("CONFIG", "rhopbyrhod")
#V = config.getfloat("CONFIG", "V")

# Ne is the number of events
Ne = int(config.getfloat("CONFIG", "Ne"))
# SpbySd is to control particle number, Np
#SpbySd = config.getfloat("CONFIG", "SpbySd")
# Np is particle number
#Np = int((SpbySd*rd**2)/(mu**2+sigma**2))
mpbymd = config.getfloat("CONFIG", "mpbymd")

Np = int(np.ceil(mpbymd / rhopbyrhod * rd**3 / (rp_cb)))
# Ne_sub is the number of events in each loop
Ne_sub = config.getint("CONFIG", "Ne_sub")
# number of loops
N_loop = int(np.ceil(Ne / Ne_sub))
# get the start loops whihc is done one by one
N_loop_start = config.getint("CONFIG", "N_loop_start")

SpbySd = Np * (rp_sq) / rd**2
mpbymd = Np * rhopbyrhod * (rp_cb) / rd**3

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
    "rp_sq": rp_sq,
    "rp_cb": rp_cb,
    "rdbyrp": rdbyrp,
    "rp": mu,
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
# make dir
particles_init_loc = os.path.join(case_loc, "particles_init")
if not os.path.exists(particles_init_loc):
    os.makedirs(particles_init_loc)
# make dir
particles_left_loc = os.path.join(case_loc, "particles_left")
if not os.path.exists(particles_left_loc):
    os.makedirs(particles_left_loc)

# the loop for the tests
for i in range(int(N_start), int(N_end + 1)):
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
    #   the attached particles are stored in the array of N*6
    #   x, y, z, rp, idx_time, idx_size
    particles_attached = np.empty((0, 6))

    # for the index loop
    # in first loop, it is attached normally
    # from the second loop, vec version is used
    # generate the particles with given SpbySd
    # particles_size is Np*3
    # rps, ldps, idx(0-Np-1)
    particles_size, fencs_orig = lpd.generate_particle_sizes_sph_sph_poly_pt_rng(rng, Np, mu, sigma, distribution, rd, ang_contact, T, viscosity, V)
    # save data
    fencs = fencs_orig.copy()
    p_name = os.path.join(particles_init_loc,f"particles_size_init_no_"+suffix)
    np.savez_compressed(p_name, rps_init=particles_size[:, 0])

    # select index using probability
    new_idx = rng.choice(len(fencs), size=1, p=fencs/np.sum(fencs))[0]
    new_particle_size = particles_size[new_idx]
    new_particle = lpd.generate_a_particle_sph_sph_poly_from_rp_ldp_pt_rng(rng, new_particle_size[0], new_particle_size[1], 1, particles_size[new_idx, 2])
    particles_attached = np.vstack((particles_attached, new_particle))
    # update the particles_size and fencs
    particles_size = np.delete(particles_size, new_idx, axis=0)
    fencs = np.delete(fencs, new_idx, axis=0)
    for idx in range(2, int(Ne_sub*N_loop_start+1)):
        # generate the next particle
        new_idx = rng.choice(len(fencs), size=1, p=fencs/np.sum(fencs))[0]
        new_particle_size = particles_size[new_idx]
        new_particle = lpd.generate_a_particle_sph_sph_poly_from_rp_ldp_pt_rng(rng, new_particle_size[0], new_particle_size[1], idx, particles_size[new_idx, 2])

        # calculate the distance to all attached particles
        d = np.linalg.norm(new_particle[:3] - particles_attached[:, :3], axis=1)
        ifOverlap = np.any(d < new_particle[3]+particles_attached[:, 3])

        if (not ifOverlap):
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
        # generate particles, the same size may appear multiple times
        idx_size = rng.choice(len(fencs), size=Ne_sub, replace=True, p=fencs/np.sum(fencs))
        # size Ne_sub * 6
        particles = lpd.generate_particles_sph_sph_poly_from_rps_ldps_pt_rng(rng, particles_size[idx_size, 0], particles_size[idx_size, 1], N_checked, particles_size[idx_size, 2], idx_size)

        attached_coords = particles_attached[:, :3]
        new_coords = particles[:, :3]
        # radius
        attached_rps = particles_attached[:, 3]
        new_rps = particles[:, 3]

        rp_max_attached = np.max(attached_rps)
        # Ne_sub*1
        search_radii = rp_max_attached + new_rps

        # 构建 KD-Tree 来加速查询
        tree = cKDTree(attached_coords)
        # check all posssible attached particles
        possible_indices = tree.query_ball_point(new_coords, r=search_radii)

        #keep_mask = np.ones(len(new_coords), dtype=bool)  # 先假设所有 a 都符合条件

        possible_attached_indices = []

        for idx_new, indices in enumerate(possible_indices):
            if len(indices) > 0:  # 只处理有可能重叠的点
                distances = np.linalg.norm(attached_coords[indices] - new_coords[idx_new], axis=1)  # 计算所有 b 的距离
                radius_sums = attached_rps[indices] + new_rps[idx_new]  # 计算半径和
                #if np.any(distances < radius_sums):  # 如果存在任何重叠
                if np.all(distances >= radius_sums):  # 如果所有 b 都符合条件
                    #keep_mask[idx_new] = False  # 标记为不符合条件
                    possible_attached_indices.append(idx_new)
                    break  # 只需要找到第一个符合条件的 b 即可

        # 4. **筛选符合条件的 a**
        #possible_attached_indices = np.where(keep_mask)[0]

        # only keep the first one
        if len(possible_attached_indices) > 0:
            idx_att = possible_attached_indices[0]
            particles_attached = np.vstack((particles_attached, particles[idx_att, :6]))
            idx_delete = particles[idx_att, 6].astype(int)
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
    # the left particle size
    p_name = os.path.join(particles_left_loc, f"particles_size_left_no_"+suffix)
    np.savez_compressed(p_name, rps_left=particles_size[:, 0])
    # df for attached particles
    df = pd.DataFrame(columns=["No.", "ifAttached", "x", "y", "z", "rp", "beta", "ldp", "Coverage", "t"])
    #
    rpsbyrd = particles_attached[:, 3]/rd
    betas = np.arctan(rpsbyrd * np.sin(ang_contact)/(1.0 - rpsbyrd * np.cos(ang_contact)))
    ldps = rd * np.cos(betas) - particles_attached[:, 3] * np.cos(ang_contact + betas)
    covs = np.sin(betas/2.0)**2
    
    N_attached = len(particles_attached)
    coverage = np.sum(covs)
    # calculate physical time
    fencs_t = fencs_orig.copy()
    t = np.zeros(N_attached)
    t[0] = lpd.calc_interval_of_quiescence_dN_rng(rng, np.sum(fencs_t), 1)
    mask = np.ones(len(fencs_orig), dtype=bool)

    for idx in range(1, N_attached):
        # calculate the time
        dN = int(particles_attached[idx, 4] - particles_attached[idx-1, 4])
        # get the idx for attached particles
        idx_att = int(particles_attached[idx-1, 5])
        mask[idx_att] = False
        fencs_t = np.where(mask, fencs_orig, 0)
        t[idx] = t[idx-1] + lpd.calc_interval_of_quiescence_dN_rng(rng, np.sum(fencs_t), dN)


    df = pd.DataFrame({
                        "No.": particles_attached[:, 4], 
                        "x": particles_attached[:, 0], 
                        "y": particles_attached[:, 1],
                        "z": particles_attached[:, 2],
                        "rp": particles_attached[:, 3],
                        "beta": betas,
                        "ldp": ldps,
                        "N_attached": np.arange(1, N_attached+1, 1, dtype=int),
                        "Coverage": np.cumsum(covs),
                        "t": t,
                    })
    
    # process early exit
    '''
    if early_exit:
        last_row = df.iloc[-1].copy()     # .copy() so we can modify safely
        last_row["No."] = Ne    # e.g. last_row["status"] = "duplicate"
        df = pd.concat([df, last_row.to_frame().T], ignore_index=True)
    '''
    df_loc = os.path.join(data_loc, f"data_no_"+suffix+".csv")
    df.to_csv(df_loc, index=False)

    # Log each parameter on a separate line
    logging.info(f"#############################################")
    logging.info(f"Test No = {i}")
    logging.info(f"rng seed = {i}")
    logging.info(f"N_attached = {N_attached}")
    logging.info(f"N_true = {np.sum(mask)}")
    logging.info(f"Coverage = {coverage}")
    logging.info(f"N_checked = {N_checked}")
    logging.info(f"Time elapsed = {end_time - start_time}")
    