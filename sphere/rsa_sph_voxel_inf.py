import logging
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
import time

import numpy as np
import pandas as pd

import libs.lib_packing_density as lpd

# this is to use the voxel method to find maximum coverage
# version 2
# based on version 1
# this use the new method, gsv, namely, consider the size
# version 3
# based on version 2
# only check the new particles to remove the voxels
# version 4
# based on version 3
# add voxels that are not split
# this version is only used when split is done
# use the size different to control the generation of new particles
# version 5
# based on version 4
# add the check of the volume of the voxels
# if it is small use uniform distribution
# version 6
# based on version 5
# use uniform distribution directly
# modify the generate, use geom for size
# version 11
# based on version 6
# first perform 2d check
# then perform 3d check
# version 12
# based on version 11
# use batch method
# version 22
# based on version 12
# some adjustment tfor v22

case_name = "sph_poly_inf_001"

current_dir = os.path.dirname(os.path.abspath(__file__))
case_loc = os.path.join(current_dir, "..", "testing_cases", case_name)

#data_names = ["data_no_001.csv"]
data_loc = os.path.join(case_loc, "data")
if os.path.exists(data_loc):
    print(f"Case name: {case_name}")
    file_names = os.listdir(data_loc)
else:
    file_names = os.listdir(case_loc)
    data_loc = case_loc

data_names = sorted([file for file in file_names if file.startswith("data") and file.endswith(".csv")])

#
sub_loc = os.path.join(case_loc, "jamming_data")
if not os.path.exists(sub_loc):
    os.makedirs(sub_loc)

# remove processed files
processed_file_names = os.listdir(sub_loc)
processed_data_names = sorted([file for file in processed_file_names if file.startswith("data") and file.endswith(".csv")])
for data_name in processed_data_names:
    if data_name in data_names:
        data_names.remove(data_name)
        print(f"Remove {data_name} from the list")


logging.basicConfig(
    filename=os.path.join(sub_loc, "gsv.log"),  # Log file name
    filemode='w',
    level=logging.INFO,     # Set logging level
    format="%(message)s",   # Log format
)

for data_name in data_names:
    start_time_all = time.time()
    # read data
    logging.info(f"!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
    logging.info(f"Start to process {data_name}")
    data = pd.read_csv(os.path.join(data_loc, data_name))
    particles_attached = np.array(data[["x", "y", "z", "rp"]])
    ldps1 = np.array(data["ldp"])

    # read log
    log_file = os.path.join(case_loc, "parameters.log")
    ang_contact = lpd.read_variable_from_log(log_file, "ang_contact")
    if ang_contact is None:
        ang_contact_deg = lpd.read_variable_from_log(log_file, "ang_contact_deg")
        ang_contact = np.deg2rad(ang_contact_deg)

    rd = lpd.read_variable_from_log(log_file, "rd")
    rp = lpd.read_variable_from_log(log_file, "rp")
    mu = lpd.read_variable_from_log(log_file, "mu")
    sigma = lpd.read_variable_from_log(log_file, "sigma")

    # set search radius for the cKDTree
    r_limit = (mu + 3.0*sigma)*2.0
    # the minumum size for 2d grids, voxels
    #rp2 = mu - 3.0 * sigma

    # initialize grid
    N_theta = 36
    N_phi = 2*N_theta
    N_size = 4
    s_min = mu - 3.0 * sigma
    s_max = mu + 3.0 * sigma

    # parameter
    lim_success = 100
    lim_failure_orig = 100000
    lim_split_2d = 8
    lim_split_3d = 20
    #
    lim_size_diff = 0.001*mu

    N_split_2d = lim_split_2d
    N_split_3d = 0

    ifBatch = True
    batch_size_positions = 1000

    # make dir

    # create init 2d grid
    grids, voxels = lpd.generate_voxels_grid_sph(N_theta, N_phi)

    # check and refine 2d grid using batch method
    grids, voxels = lpd.voxel_check_sph_batch(grids, voxels, particles_attached[:, :3], particles_attached[:, 3], ldps1, s_min, ang_contact, rd, r_limit, N_split_2d, ifBatch, batch_size_positions)

    N_voxels = len(voxels)
    print("N_2d_voxels: ", N_voxels)
    if N_voxels == 0:
        break

    # create init 3d grid
    sizes, voxels = lpd.generate_voxels_grid_sph_gsv_from_sph_geom(voxels, N_size, s_min, s_max)
    
    N_voxels = len(voxels)
    print("N_3d_voxels: ", N_voxels)

    while N_split_3d < lim_split_3d:
        start_time = time.time()

        # reset N_failure and N_success
        N_failure = 0
        N_success = 0
        # initialize new attached particles
        new_attached = np.empty((0, 4))
        new_ldps = np.empty(0)

        # update lim_failure when N_voxels are small
        if N_voxels < 50:
            lim_failure = lim_failure_orig // 100
        elif N_voxels < 100:
            lim_failure = lim_failure_orig // 10
        else:
            lim_failure = lim_failure_orig
        
        # modify lim_success
        lim_success = int(max(np.power(N_voxels, 0.4), 5))
        # do the loop
        while N_success < lim_success and N_failure < lim_failure:
            # print
            print(f"\rN_split_3d: {N_split_3d}, N_voxels:{N_voxels}, N_success: {N_success}, N_failue: {N_failure}", end="", flush=True)
            # write log
            # random select a voxel
            idx = np.random.randint(0, len(voxels))
            voxel = voxels[idx]
            # random select a particle from the voxel
            #theta_new = np.random.uniform(np.min(grids[voxel[:4]][:, 0]), np.max(grids[voxel[:4]][:, 0]))
            cos_new = np.random.uniform(np.cos(np.min(grids[voxel[:4]][:, 0])), np.cos(np.max(grids[voxel[:4]][:, 0])))
            theta_new = np.arccos(cos_new)
            phi_new = np.random.uniform(np.min(grids[voxel[:4]][:, 1]), np.max(grids[voxel[:4]][:, 1]))

            rp_new = lpd.bounded_normal(mu, sigma, sizes[voxel[4]], sizes[voxel[5]])
            # calculate ldp_new
            ldp_new = lpd.calc_ldps(rp_new, ang_contact, rd)

            # calculate the position
            x = ldp_new * np.sin(theta_new) * np.cos(phi_new)
            y = ldp_new * np.sin(theta_new) * np.sin(phi_new)
            z = ldp_new * np.cos(theta_new)

            # construct new particle
            particle = np.array([x, y, z, rp_new])

            # check if overlap
            d = np.linalg.norm(particle[:3] - particles_attached[:, :3], axis=1)

            ifOverlap = np.any(d < particle[3]+particles_attached[:, 3])

            if not ifOverlap:
                # not overla, add the new particle
                new_attached = np.vstack((new_attached, particle))
                new_ldps = np.append(new_ldps, ldp_new)
                # particles_attached should be updated here
                # because it is used in checking overlap
                particles_attached = np.vstack((particles_attached, particle))
                ldps1 = np.append(ldps1, ldp_new)
                N_success += 1
            else:
                N_failure += 1
        
        if N_failure < lim_failure:
            # this means the above loop ends because N_success >= lim_success
            # so there must be new attached particles
            grids, sizes, voxels = lpd.remove_voxels_tree2_gsv_batch(grids, sizes, voxels, new_attached[:, :3], new_attached[:, 3], new_ldps, ang_contact, rd, r_limit, ifBatch, batch_size_positions)

            N_voxels = len(voxels)
            #logging.info(f"Don't split, {len(new_attached)} new particles attached, N_voxels = {N_voxels}")
        
            if N_voxels == 0:
                logging.info(f"End because no empty voxel left!")
                break
        else:
            # there are too many failures, split the voxels
            # do the split
            # this requires all particles attached
            # if there are new particles attached, remove first and then split
            indices_to_remove, indices_not_split = lpd.get_voxels_indices_to_remove_and_not_split_tree2_gsv_batch(grids, sizes, voxels, particles_attached[:, :3], particles_attached[:, 3], ldps1, ang_contact, rd, r_limit, batch_size_positions)
            
            # get indeices_to_split
            indices_to_split = lpd.get_indices_to_split_from_indices_not_split(len(voxels), indices_to_remove, indices_not_split)
            
            # do the remove
            grids, sizes, voxels = lpd.remove_by_indices_voxels_grid_sph_gsv(grids, sizes, voxels, indices_to_remove)

            N_voxels = len(voxels)
            #logging.info(f"Before split, {len(new_attached)} new particles attached, N_voxels = {N_voxels}")

            if N_voxels == 0:
                logging.info(f"End because no empty voxel left!")
                break

            # do the split
            grids, sizes, voxels =lpd.split_voxels_grid_sph_gsv(grids, sizes, voxels, indices_to_split)
            
            # update split num
            N_split_3d = N_split_3d + 1

            # check the volume of voxels
            theta_min, theta_max = np.min(grids[voxels[0, :4]][:, 0]), np.max(grids[voxels[0, :4]][:, 0])
            phi_min, phi_max = np.min(grids[voxels[0, :4]][:, 1]), np.max(grids[voxels[0, :4]][:, 1])

            dtheta = np.abs(theta_max - theta_min)
            dphi = np.abs(phi_max - phi_min)
            dsize = np.fabs(sizes[voxels[0, 4]] - sizes[voxels[0, 5]])
            logging.info(f"min(dtheta)={dtheta}, min(dphi)={dphi}, min(dsize)={dsize}")

            if dtheta < 1e-16 or dphi < 1e-16 or dsize < 1e-16:
                (f"---------------------------------------------")
                logging.info(f"End because the volume of voxels are too small!")
                
                break
            
            # remove with all attached particles
            grids, sizes, voxels = lpd.remove_voxels_tree2_gsv_batch(grids, sizes, voxels, particles_attached[:, :3], particles_attached[:, 3], ldps1, ang_contact, rd, r_limit, ifBatch, batch_size_positions)
            
            N_voxels = len(voxels)
            if N_voxels == 0:
                logging.info(f"End because no empty voxel left!")
                break
            
            logging.info(f"#############################################")
            logging.info(f"Test N_split_3d = {N_split_3d}")

        end_time = time.time()

        logging.info(f"--------- subloop in N_split_3d = {N_split_3d} ---------")
        logging.info(f"N_success = {N_success}")
        logging.info(f"N_failure = {N_failure}")
        logging.info(f"N_attached = {len(particles_attached)}")
        logging.info(f"N_attached_new = {len(new_attached)}")
        logging.info(f"Voxel number = {len(voxels)}")
        logging.info(f"Time elapsed = {end_time - start_time}")


    # store it to a df file
    df = pd.DataFrame(columns=["No.", "ifAttached", "x", "y", "z", "rp", "beta", "psi", "ldp", "Coverage", "Coverage_eff"])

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
                        "No.": np.arange(1, N_attached+1, 1, dtype=int), 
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

    df_loc = os.path.join(sub_loc, data_name)
    df.to_csv(df_loc, index=False)
    logging.info(f"##############################################")
    logging.info(f"Maximum N_attached = {N_attached}")
    logging.info(f"Maximum coverage = {coverage}")

    end_time_all = time.time()
    logging.info(f"Total time elapsed = {end_time_all - start_time_all}")
