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
# bsed on version 12
# this is to check for the case of limited particle numbers
# this is only to add from the left particles
# version 32
# based on version 31
# this is to improve efficiency
# filter voxels without suitable particles
# version 42
# based on version 32
# this is compitatlbe with v42
# this use lpd_v6 to read the parameters
# this use the new vm method

case_names = ["sph_poly_001"]

for case_name in reversed(case_names):

    current_dir = os.path.dirname(os.path.abspath(__file__))
    case_loc = os.path.join(current_dir, "..", "testing_cases", case_name)

    print(f"processing: {case_name}")

    data_loc = os.path.join(case_loc, "data")
    particle_loc = os.path.join(case_loc, "particles_left")

    jamming_loc = os.path.join(case_loc, "jamming_data")
    if not os.path.exists(jamming_loc):
        os.makedirs(jamming_loc)

    data_names, particle_names = lpd.get_data_file_names(data_loc, particle_loc, jamming_loc)

    # create log file
    logging.basicConfig(
        filename=os.path.join(jamming_loc, "jamming.log"),  # Log file name
        filemode='w',
        level=logging.INFO,     # Set logging level
        format="%(message)s",   # Log format
    )

    # rewrite log
    logger = logging.getLogger()
    logger.handlers.clear()  # Clear existing handlers
    logger.setLevel(logging.INFO)  # Set logging level

    fh = logging.FileHandler(os.path.join(jamming_loc, "jamming.log"), mode='w', encoding='utf-8')
    fmt = logging.Formatter("%(asctime)s - %(message)s")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    for data_name, particle_name in zip(data_names, particle_names):
        print(f"processing data: {data_name}, particle: {particle_name}")
        start_time_all = time.time()

        if data_name[-7:-4] != particle_name[-7:-4]:
            raise ValueError(f"data_name and particle_name are not matched! {data_name} != {particle_name}")
        # set rng seed
        rng_seed = int(data_name[-7:-4])
        rng = np.random.default_rng(seed=rng_seed)

        # write 
        logger.info(f"---------------------------------------------")
        logger.info(f"Processing data: {data_name}")
        logger.info(f"rng_seed: {rng_seed}")
        
        # read data and left particles
        data = pd.read_csv(os.path.join(data_loc, data_name))
        particles_left = np.load(os.path.join(particle_loc, particle_name))
        particles_orig = particles_left['rps_left']

        particles_attached = np.array(data[["x", "y", "z", "rp"]])
        ldps1 = np.array(data["ldp"])
        N_attached_0 = len(particles_attached)
        print(len(particles_orig), len(particles_attached), len(ldps1))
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
        T = lpd.read_variable_from_log(log_file, "T")
        viscosity = lpd.read_variable_from_log(log_file, "viscosity")
        V = lpd.read_variable_from_log(log_file, "V")

        # set search radius for the cKDTree
        r_limit = (mu + 3.0*sigma)*2.0

        # initialize grid
        N_theta = 36
        N_phi = 2*N_theta
        N_size = 4
        s_min = mu - 3.0 * sigma
        s_max = mu + 3.0 * sigma

        # parameter
        lim_success = 100
        lim_failure_orig = 100000
        lim_split_2d = 3
        lim_split_3d = 20
        #

        N_split_2d = lim_split_2d
        N_split_3d = 0

        ifBatch = True
        batch_size_positions = 1000

        # remove
        # create init 2d grid
        grids, voxels = lpd.generate_voxels_grid_sph(N_theta, N_phi)
        # check and refine 2d grid using batch method
        grids, voxels = lpd.voxel_check_sph_batch(grids, voxels, particles_attached[:, :3], particles_attached[:, 3], ldps1, s_min, ang_contact, rd, r_limit, N_split_2d, ifBatch, batch_size_positions)
        
        N_voxels = len(voxels)
        print("N_2d_voxels: ", N_voxels)
        if N_voxels == 0:
            logger.info(f"End because no left voxels!")
            break

        # create init 3d grid
        sizes, voxels = lpd.generate_voxels_grid_sph_gsv_from_sph_geom(voxels, N_size, s_min, s_max)
        N_voxels = len(voxels)
        print(f"before 1st remove N_3d_voxels: {N_voxels}, maximum size: {np.max(sizes)}")
        # perform first remove
        grids, sizes, voxels = lpd.remove_voxels_tree2_gsv_batch(grids, sizes, voxels, particles_attached[:, :3], particles_attached[:, 3], ldps1, ang_contact, rd, r_limit, ifBatch, batch_size_positions)

        N_voxels = len(voxels)
        print(f"after 1st remove N_3d_voxels: {N_voxels}, maximum size: {np.max(sizes)}")
        if N_voxels == 0:
            logger.info(f"End because no empty voxel left!")
            break

        # update particles and fencs according to the new voxels
        particles = particles_orig[particles_orig <= np.max(sizes)]
        fencs = lpd.calc_fencs_brownian_from_rps(rd, particles, T, viscosity, V)
        print(f"after 1st remove N_left_particles: {len(particles)}, maximum size: {np.max(particles)}")

        if len(particles) == 0:
            logger.info(f"End because no left particles!")
            break

        # filter voxels according to the size of particles
        # do the remove
        indices_to_remove = lpd.filter_voxels_accroding_to_finite_particles(sizes, voxels, particles)
        grids, sizes, voxels = lpd.remove_by_indices_voxels_grid_sph_gsv(grids, sizes, voxels, indices_to_remove)

        N_voxels = len(voxels)
        print(f"after filter by particles N_3d_voxels: {N_voxels}, maximum size: {np.max(sizes)}")
        if N_voxels == 0:
            logger.info(f"End because no empty voxel left!")
            break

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
            elif N_voxels < 200:
                lim_failure = lim_failure_orig // 5
            elif N_voxels < 500:
                lim_failure = lim_failure_orig // 2
            else:
                lim_failure = lim_failure_orig
            
            # modify lim_success
            lim_success = 10
            # do the loop
            while N_success < lim_success and N_failure < lim_failure:
                # print
                N_voxels = len(voxels)
                if N_voxels == 0:
                    logger.info(f"End because no empty voxel left!")
                    break
                # write log
                # random select a voxel
                idx = rng.integers(len(voxels))
                voxel = voxels[idx]
                # random select a particle from the left particles
                eligible_indices = np.where((particles >= sizes[voxel[4]]) & (particles <= sizes[voxel[5]]))[0]

                if len(eligible_indices) == 0:
                    # no particles in the voxel, remove the voxel
                    grids, sizes, voxels = lpd.remove_by_indices_voxels_grid_sph_gsv(grids, sizes, voxels, [idx])
                    N_failure += 1
                    continue

                idx_p = rng.choice(eligible_indices, size=1, p=fencs[eligible_indices]/np.sum(fencs[eligible_indices]))[0]
                # there is a particle
                rp_new = particles[idx_p]

                lo, hi = sorted((
                    np.cos(np.min(grids[voxel[:4]][:, 0])), 
                    np.cos(np.max(grids[voxel[:4]][:, 0]))
                ))
                cos_theta_new = rng.uniform(lo, hi)
                theta_new = np.arccos(cos_theta_new)
                phi_new = rng.uniform(np.min(grids[voxel[:4]][:, 1]), np.max(grids[voxel[:4]][:, 1]))

                ldp_new = lpd.calc_ldps(rp_new, ang_contact, rd)

                # calculate the position
                x = ldp_new * np.sin(theta_new) * np.cos(phi_new)
                y = ldp_new * np.sin(theta_new) * np.sin(phi_new)
                z = ldp_new * np.cos(theta_new)

                # construct new particle
                particle_new = np.array([x, y, z, rp_new])

                # check if overlap
                d = np.linalg.norm(particle_new[:3] - particles_attached[:, :3], axis=1)

                ifOverlap = np.any(d < particle_new[3]+particles_attached[:, 3])

                if not ifOverlap:
                    # not overla, add the new particle
                    new_attached = np.vstack((new_attached, particle_new))
                    new_ldps = np.append(new_ldps, ldp_new)
                    # particles_attached should be updated here
                    # because it is used in checking overlap
                    particles_attached = np.vstack((particles_attached, particle_new))
                    # remove the particle from the left particles
                    particles = np.delete(particles, idx_p)  # Removes the element at idx_p
                    fencs = np.delete(fencs, idx_p)  # Removes the element at idx_p from fencs
                    ldps1 = np.append(ldps1, ldp_new)
                    N_success += 1
                else:
                    N_failure += 1

            if len(particles) == 0:
                logger.info(f"End because no left particles!")
                break

            if len(voxels) == 0:
                logger.info(f"End because no empty voxel left!")
                break
            
            if N_failure < lim_failure:
                # this means the above loop ends because N_success >= lim_success
                # so there must be new attached particles
                grids, sizes, voxels = lpd.remove_voxels_tree2_gsv_batch(grids, sizes, voxels, new_attached[:, :3], new_attached[:, 3], new_ldps, ang_contact, rd, r_limit, ifBatch, batch_size_positions)

                N_voxels = len(voxels)
                #logger.info(f"Don't split, {len(new_attached)} new particles attached, N_voxels = {N_voxels}")
            
                if N_voxels == 0:
                    logger.info(f"End because no empty voxel left!")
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
                #logger.info(f"Before split, {len(new_attached)} new particles attached, N_voxels = {N_voxels}")

                if N_voxels == 0:
                    logger.info(f"End because no empty voxel left!")
                    break

                # do the split
                grids, sizes, voxels = lpd.split_voxels_grid_sph_gsv(grids, sizes, voxels, indices_to_split)
                
                # update split num
                N_split_3d = N_split_3d + 1

                # check the volume of voxels
                theta_min, theta_max = np.min(grids[voxels[0, :4]][:, 0]), np.max(grids[voxels[0, :4]][:, 0])
                phi_min, phi_max = np.min(grids[voxels[0, :4]][:, 1]), np.max(grids[voxels[0, :4]][:, 1])

                dtheta = np.abs(theta_max - theta_min)
                dphi = np.abs(phi_max - phi_min)
                dsize = np.fabs(sizes[voxels[0, 4]] - sizes[voxels[0, 5]])
                logger.info(f"min(dtheta)={dtheta}, min(dphi)={dphi}, min(dsize)={dsize}")

                if dtheta < 1e-16 or dphi < 1e-16 or dsize < 1e-16:
                    (f"---------------------------------------------")
                    logger.info(f"End because the volume of voxels are too small!")
                    
                    break
                
                # remove with all attached particles
                grids, sizes, voxels = lpd.remove_voxels_tree2_gsv_batch(grids, sizes, voxels, particles_attached[:, :3], particles_attached[:, 3], ldps1, ang_contact, rd, r_limit, ifBatch, batch_size_positions)
                
                N_voxels = len(voxels)
                if N_voxels == 0:
                    logger.info(f"End because no empty voxel left!")
                    break
                
                # filter voxels according to the size of particles
                indices_to_remove = lpd.filter_voxels_accroding_to_finite_particles(sizes, voxels, particles)
                grids, sizes, voxels = lpd.remove_by_indices_voxels_grid_sph_gsv(grids, sizes, voxels, indices_to_remove)

                N_voxels = len(voxels)
                if N_voxels == 0:
                    logger.info(f"End because no empty voxel left!")
                    break

                logger.info(f"#############################################")
                logger.info(f"Test N_split_3d = {N_split_3d}")
            
            # update particles and fencs according to the new voxels
            print(f"\rN_split_3d: {N_split_3d}, N_voxels:{N_voxels}, N_success: {N_success}, N_failue: {N_failure}", end="", flush=True)

            particles = particles[particles <= np.max(sizes)]
            fencs = lpd.calc_fencs_brownian_from_rps(rd, particles, T, viscosity, V)
            if len(particles) == 0:
                logger.info(f"End because no left particles!")
                break

            end_time = time.time()

            #logger.info(f"--------- subloop in N_split_3d = {N_split_3d} ---------")
            #logger.info(f"N_success = {N_success}")
            #logger.info(f"N_failure = {N_failure}")
            #logger.info(f"N_attached = {len(particles_attached)}")
            #logger.info(f"N_attached_new = {len(new_attached)}")
            logger.info(f"Voxel number = {len(voxels)}")
            logger.info(f"Time elapsed = {end_time - start_time}")

        #
        #print(np.min(particles), np.sort(particles)[:10])
        N_attached_1 = len(particles_attached)
        #dNatt = N_attached_1 - N_attached_0
        p_name = os.path.join(jamming_loc, f"particles_size_left_no_"+data_name[-7:-4])
        particles = particles_orig[np.isin(particles_orig, particles_attached[:, 3], invert=True)]
        np.savez_compressed(p_name, rps_left=particles)

        # store it to a df file
        df = pd.DataFrame(columns=["No.", "x", "y", "z", "rp", "beta", "ldp", "Coverage"])

        rpsbyrd = particles_attached[:, 3]/rd
        betas = np.arctan(rpsbyrd * np.sin(ang_contact)/(1.0 - rpsbyrd * np.cos(ang_contact)))
        ldps = rd * np.cos(betas) - particles_attached[:, 3] * np.cos(ang_contact + betas)
        covs = np.sin(betas/2.0)**2
        N_attached = len(particles_attached)
        coverage = np.sum(covs)

        df = pd.DataFrame({
                            "No.": np.arange(1, N_attached+1, 1, dtype=int), 
                            "x": particles_attached[:, 0], 
                            "y": particles_attached[:, 1],
                            "z": particles_attached[:, 2],
                            "rp": particles_attached[:, 3],
                            "beta": betas,
                            "ldp": ldps,
                            "Coverage": np.cumsum(covs),
                        })

        df_loc = os.path.join(jamming_loc, data_name)
        df.to_csv(df_loc, index=False)
        logger.info(f"##############################################")
        logger.info(f"N_attached before add: {N_attached_0}")
        logger.info(f"N_attached after add: {N_attached_1}")
        logger.info(f"Number of add: {N_attached_1 - N_attached_0}")
        logger.info(f"Maximum N_attached = {N_attached}")
        logger.info(f"Maximum coverage = {coverage}")

        end_time_all = time.time()
        logger.info(f"Total time elapsed = {end_time_all - start_time_all}")