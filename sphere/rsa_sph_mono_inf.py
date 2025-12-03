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


code_version = "rsa_sph_mono_inf.py"
case_name = "sph_mono_inf_001"

current_dir = os.path.dirname(os.path.abspath(__file__))
case_loc = os.path.join(current_dir, "..", "testing_cases", case_name)

print(f"Case name: {case_name}")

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
N_test = config.getint("CONFIG", "N_test") # the number of tests
# the start number of the test, in case of continue
# now it is start from 1
N_start = config.getint("CONFIG", "N_start")

# particle size and droplet size
# normal distribution
distribution = config.get("CONFIG", "distribution") # "normal" or "uniform"
mu = config.getfloat("CONFIG", "mu")        # mean
CV = config.getfloat("CONFIG", "CV")        # coefficient of variation
sigma = mu * CV # standard deviation

# droplet size
rpbyrd = config.getfloat("CONFIG", "rpbyrd")
rd = mu / rpbyrd

# contact angle
ang_contact_deg = config.getfloat("CONFIG", "ang_contact_deg")
ang_contact = np.radians(ang_contact_deg)

# SpbySd = 1/2 * Np * rp^2 / rd^2
Ne = int(config.getfloat("CONFIG", "Ne"))
Ng = int(config.getfloat("CONFIG", "Ng"))
Np = int(Ng)
Ng_num = int(Ne/Ng)
#SpbySd = config.getfloat("CONFIG", "SpbySd")
SpbySd = 0.5 * Np * rpbyrd **2
# this is the loop for Np
# Ne_sub is the number of particles in each loop
Ne_sub = config.getint("CONFIG", "Ne_sub")
N_loop = int(np.ceil(Np / Ne_sub))
#batch_size = Ne_sub
Np = int (Ne_sub*N_loop)

#print(Ne, Ng, Np, N_loop, Ne_sub)
# write the parameters to the log file

log_to_write = dict(
    case_name=case_name,
    code_version=code_version,
    N_test=N_test,
    distribution=distribution,
    mu=mu,
    CV=CV,
    sigma=sigma,
    rpbyrd=rpbyrd,
    rd=rd,
    ang_contact_deg=ang_contact_deg,
    ang_contact=ang_contact,
    SpbySd=SpbySd,
    Ng=Ng,
    Np=Np,
    Ne=Ne,
    Ne_sub=Ne_sub,
    N_loop=N_loop
)
lpd.write_log(log_to_write, logging)

# make dir
data_loc = os.path.join(case_loc, "data")
if not os.path.exists(data_loc):
    os.makedirs(data_loc)

# the loop for the tests
for i in range(int(N_start), int(N_start+N_test), 1):
    # perform N_test times
    print(f"\rTest No. {i}", end="", flush=True)
    # data initialization
    start_time = time.time()
    suffix = str(i).zfill(3)

    # initialize the attached particles
    # the attached particles are stored in the array
    # the array is N*5
    # x, y, z, rp, idx
    particles_attached = np.empty((0, 5))

    for idx_gen in range(Ng_num):
        # generate particles
        particles_all = lpd.generate_particles_sph_sph_poly_compact_batch_mono(Np, mu, sigma, distribution, rd, ang_contact, idx_gen)

        particles_batches = np.array_split(particles_all, N_loop)
        
        # for the index loop
        # in first loop, it is attached normally
        # from the second loop, vec version is used
        for index_loop, particles in enumerate(particles_batches):
            if index_loop == 0 and idx_gen == 0:
                # this is the first loop, RSA are performed one by one
                # for the first particle
                particles_attached = np.vstack((particles_attached, particles[0, :]))
                # for the rest of the particles
                for j in range(1, Ne_sub):
                    # check if the particle is attached to the surface
                    d = np.linalg.norm(particles[j, :3] - particles_attached[:, :3], axis=1)
                    ifOverlap = np.any(d < particles[j, 3]+particles_attached[:, 3])

                    if not ifOverlap:
                        particles_attached = np.vstack((particles_attached, particles[j, :]))
            else:
                # this is the latter loops, use vec version
                # coverage is large, so check is performed for arrays
                # it should be noted attached_coords is N*3
                # new_coods is Np*3
                # N << Np
                # so the order makes effects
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

                keep_mask = np.ones(len(new_coords), dtype=bool)  # 先假设所有 a 都符合条件

                for idx_new, indices in enumerate(possible_indices):
                    if len(indices) > 0:  # 只处理有可能重叠的点
                        distances = np.linalg.norm(attached_coords[indices] - new_coords[idx_new], axis=1)  # 计算所有 b 的距离
                        radius_sums = attached_rps[indices] + new_rps[idx_new]  # 计算半径和
                        if np.any(distances < radius_sums):  # 如果存在任何重叠
                            keep_mask[idx_new] = False  # 标记为不符合条件

                # 4. **筛选符合条件的 a**
                possible_attached_indices = np.where(keep_mask)[0]

                # this is better than the vector version
                if len(possible_attached_indices) > 0:
                    attached_indices = [possible_attached_indices[0]]  # Always include the first index

                    for idx in possible_attached_indices[1:]:  # Start checking from the second element
                        x1, y1, z1, r1 = particles[idx, :4]
                        
                        is_overlapping = False
                        for attached_idx in attached_indices:
                            x2, y2, z2, r2 = particles[attached_idx, :4]
                            distance = np.linalg.norm([x1 - x2, y1 - y2, z1 - z2])
                            
                            if distance < (r1 + r2):  # Check for overlap
                                is_overlapping = True
                                break
                        
                        if not is_overlapping:
                            attached_indices.append(idx)
                    
                    # update 
                    for idx in attached_indices:
                        particles_attached = np.vstack((particles_attached, particles[idx, :]))
                                
    # time only for calculation, ignore the data storage
    end_time = time.time()
    # store the data
    # df for attached particles
    df = pd.DataFrame(columns=["No.", "ifAttached", "x", "y", "z", "rp", "beta", "psi", "ldp", "Coverage", "Coverage_eff"])
    #
    rpsbyrd = particles_attached[:, 3]/rd
    betas = np.arctan(rpsbyrd * np.sin(ang_contact)/(1.0 - rpsbyrd * np.cos(ang_contact)))
    ldps = rd * np.cos(betas) - particles_attached[:, 3] * np.cos(ang_contact + betas)
    psis = np.arcsin(particles_attached[:, 3]/ldps)
    covs = np.sin(betas/2.0)**2
    covs_eff = np.sin(psis/2.0)**2

    N_attached = len(particles_attached)
    coverage = np.sum(covs)
    coverage_eff = np.sum(covs_eff)
    df = pd.DataFrame({
                        "No.": particles_attached[:, 4], 
                        "x": particles_attached[:, 0], 
                        "y": particles_attached[:, 1],
                        "z": particles_attached[:, 2],
                        "rp": particles_attached[:, 3],
                        "beta": betas,
                        "psi": psis,
                        "ldp": ldps,
                        "N_attached": np.arange(1, N_attached+1, 1, dtype=int),
                        "Coverage": np.cumsum(covs),
                        "Coverage_eff": np.cumsum(covs_eff)
                    })

    df_loc = os.path.join(data_loc, f"data_no_"+suffix+".csv")
    df.to_csv(df_loc, index=False)

    # Log each parameter on a separate line
    logging.info(f"#############################################")
    logging.info(f"Test No = {i}")
    logging.info(f"N_attached = {N_attached}")
    logging.info(f"Coverage = {coverage}")
    logging.info(f"Coverage_eff = {coverage_eff}")
    logging.info(f"Time elapsed = {end_time - start_time}")
    