import logging
import os
import re

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.spatial import cKDTree

# version 2
# improve the efficiency
# add incircle check
# modify particle to store L/2 and W/2, and circumcircle radius
# remove empty check
# version 3
# add voxel methods
# version 4
# add polydisperse particles
# version 5
# modify the sampling method
# add collision frequency
# version 6
# based on v5
# remove unnecessary functions


################# GENERAL FUNCTIONS #################
# write setups to log file
def write_log(write_dict, logger=logging):
    logger.info(f"########## General Information ##########")
    for key, value in write_dict.items():
        if isinstance(value, float):
            logger.info(f"{key} = {value:.6e}")
        elif isinstance(value, int):
            logger.info(f"{key} = {value:d}")
        else:
            logger.info(f"{key} = {value}")


def read_variable_from_log(log_file, var_name, as_type=float):
    _NUM = r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?"

    pattern = re.compile(rf"\b{re.escape(var_name)}\s*=\s*({_NUM})")

    with open(log_file, "r", encoding="utf-8") as f:
        for line in f:
            match = pattern.search(line)
            if match:
                val = match.group(1)
                return as_type(val) if as_type is not str else val

    #raise ValueError(f"Variable '{var_name}' not found in {log_file}")
    return None  # If the variable is not found, return None


# generate particle size distribution
def generate_particle_size_distribution_rng(rng, size, mu, sigma, distribution="normal"):
    if distribution == "normal":
        samples = rng.normal(mu, sigma, int(size * 1.1))  # Generate extra samples
        samples = samples[(samples >= mu - 3 * sigma) & (samples <= mu + 3 * sigma)]

        # If too many were filtered, regenerate until we have enough
        while len(samples) < size:
            extra_samples = rng.normal(mu, sigma, int(size * 0.1))
            extra_samples = extra_samples[(extra_samples >= mu - 3 * sigma) & (extra_samples <= mu + 3 * sigma)]
            samples = np.concatenate((samples, extra_samples))

        samples = samples[:size]  # Ensure exact size
    elif distribution == "lognormal":
        #print("Using lognormal distribution")
        mu_log = np.log(mu**2 / np.sqrt(sigma**2 + mu**2))
        sigma_log = np.sqrt(np.log(1 + (sigma**2 / mu**2)))
        x_low = np.exp(mu_log - 3 * sigma_log)  
        x_high = np.exp(mu_log + 3 * sigma_log)

        samples = rng.lognormal(mu_log, sigma_log, int(size * 1.1))  # Generate extra samples
        samples = samples[(samples >= x_low) & (samples <= x_high)]

        while len(samples) < size:
            extra_samples = rng.lognormal(mu_log, sigma_log, int(size * 0.1))

            extra_samples = extra_samples[(extra_samples >= x_low) & (extra_samples <= x_high)]
            samples = np.concatenate((samples, extra_samples))
        samples = samples[:size]  # Ensure exact size

    else:
        raise ValueError(f"Unknown distribution: {distribution}")

    return samples


def generate_particles_cap_compact_batch_poly(Np, distribution, mu, sigma, lpbydp, rd, ang_contact, idx_gen):
    # generate the particle size distribution
    rng = np.random.default_rng()
    lps = generate_particle_size_distribution_rng(rng, Np, mu, sigma, distribution)

    rps = lps / (lpbydp * 2.0)
    rpsbyrd = rps/rd
    betas = np.arctan(rpsbyrd * np.sin(ang_contact)/(1.0 - rpsbyrd * np.cos(ang_contact)))
    ldps = rd * np.cos(betas) - rps * np.cos(ang_contact + betas)

    cos_theta = np.random.uniform(-1, 1, Np)
    theta = np.arccos(cos_theta)
    phi = np.random.uniform(0, 2 * np.pi, Np)
    #print(ldps)
    x = ldps * np.cos(phi) * np.sin(theta)
    y = ldps * np.sin(phi) * np.sin(theta)
    z = ldps * np.cos(theta)

    centers = np.stack([x, y, z], axis=1)
    normals = centers / np.linalg.norm(centers, axis=1, keepdims=True)

    # Robust temps
    temps = np.tile(np.array([0, 0, 1]), (Np, 1))
    parallel_mask = np.isclose(normals @ np.array([0, 0, 1]), 1.0)
    temps[parallel_mask] = np.array([1, 0, 0])

    # Tangents
    tangent1s = np.cross(normals, temps)
    tangent1s /= np.linalg.norm(tangent1s, axis=1, keepdims=True)

    tangent2s = np.cross(normals, tangent1s)
    tangent2s /= np.linalg.norm(tangent2s, axis=1, keepdims=True)

    # Random directions in tangent plane
    angles = np.random.uniform(0, 2 * np.pi, Np)
    directions = np.cos(angles)[:, None] * tangent1s + np.sin(angles)[:, None] * tangent2s
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    # Capsule endpoints
    dls = (lps - 2 * rps) / 2.0

    A1s = centers - directions * dls[:, np.newaxis]
    B1s = centers + directions * dls[:, np.newaxis]

    # Pack particle data
    indices = np.arange(1, Np + 1) + idx_gen * Np

    particles = np.column_stack((A1s, B1s, rps , lps, indices))
    
    return particles



def generate_particles_cap_compact_batch_mono(Np, rp, lp, rd, ang_contact, idx_gen):
    # generate the particle size distribution
    rpbyrd = rp/rd
    beta = np.arctan(rpbyrd * np.sin(ang_contact)/(1.0 - rpbyrd * np.cos(ang_contact)))
    ldp = rd * np.cos(beta) - rp * np.cos(ang_contact + beta)
    
    rps = np.full(Np, rp)
    ldps = np.full(Np, ldp)
    lps = np.full(Np, lp)

    cos_theta = np.random.uniform(-1, 1, Np)
    theta = np.arccos(cos_theta)
    phi = np.random.uniform(0, 2 * np.pi, Np)
    #print(ldps)
    x = ldps * np.cos(phi) * np.sin(theta)
    y = ldps * np.sin(phi) * np.sin(theta)
    z = ldps * np.cos(theta)

    centers = np.stack([x, y, z], axis=1)
    normals = centers / np.linalg.norm(centers, axis=1, keepdims=True)

    # Robust temps
    temps = np.tile(np.array([0, 0, 1]), (Np, 1))
    parallel_mask = np.isclose(normals @ np.array([0, 0, 1]), 1.0)
    temps[parallel_mask] = np.array([1, 0, 0])

    # Tangents
    tangent1s = np.cross(normals, temps)
    tangent1s /= np.linalg.norm(tangent1s, axis=1, keepdims=True)

    tangent2s = np.cross(normals, tangent1s)
    tangent2s /= np.linalg.norm(tangent2s, axis=1, keepdims=True)

    # Random directions in tangent plane
    angles = np.random.uniform(0, 2 * np.pi, Np)
    directions = np.cos(angles)[:, None] * tangent1s + np.sin(angles)[:, None] * tangent2s
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    # Capsule endpoints
    dl = (lp - 2 * rp) / 2.0
    #centers = 
    A1s = centers - directions * dl
    B1s = centers + directions * dl

    # Pack particle data
    indices = np.arange(1, Np + 1) + idx_gen * Np

    particles = np.column_stack((A1s, B1s, rps , lps, indices))
    
    return particles

def bounded_normal(mu, sigma, v_min=0, v_max=1):
    """Generate a random value from N(mu, sigma) within [mu-3sigma, mu+3sigma]"""
    while True:
        value = np.random.normal(mu, sigma)
        if v_min <= value <= v_max:
            return value
        

def generate_particles_sph_sph_poly_compact_batch_gen(Np, mu, sigma, distribution, rd, ang_contact, idx_gen):
    # generate the particle size distribution
    rng = np.random.default_rng()
    rps = generate_particle_size_distribution_rng(rng, Np, mu, sigma, distribution)

    rpsbyrd = rps/rd
    betas = np.arctan(rpsbyrd * np.sin(ang_contact)/(1.0 - rpsbyrd * np.cos(ang_contact)))
    ldps = rd * np.cos(betas) - rps * np.cos(ang_contact + betas)
    #psis = np.arcsin(rps/ldps)
    #covs = np.sin(betas/2.0)**2
    #covs_eff = np.sin(psis/2.0)**2
    # the new particles
    #theta = np.random.uniform(0, np.pi, Np)
    cos_theta = np.random.uniform(-1, 1, Np)
    theta = np.arccos(cos_theta)
    phi = np.random.uniform(0, 2 * np.pi, Np)
    x = ldps * np.cos(phi) * np.sin(theta)
    y = ldps * np.sin(phi) * np.sin(theta)
    z = ldps * np.cos(theta)
    indices = np.arange(1, Np+1, 1) + idx_gen * Np
    particles = np.array([x, y, z, rps, indices]).T
    
    return particles


def generate_particles_sph_sph_poly_compact_batch_mono(Np, mu, sigma, distribution, rd, ang_contact, idx_gen):
    # generate the particle size distribution
    rp = mu
    rpbyrd = rp/rd
    beta = np.arctan(rpbyrd * np.sin(ang_contact)/(1.0 - rpbyrd * np.cos(ang_contact)))
    ldp = rd * np.cos(beta) - rp * np.cos(ang_contact + beta)
    
    rps = np.full(Np, mu)
    ldps = np.full(Np, ldp)

    cos_theta = np.random.uniform(-1, 1, Np)
    theta = np.arccos(cos_theta)
    phi = np.random.uniform(0, 2 * np.pi, Np)
    x = ldps * np.cos(phi) * np.sin(theta)
    y = ldps * np.sin(phi) * np.sin(theta)
    z = ldps * np.cos(theta)
    indices = np.arange(1, Np+1, 1) + idx_gen * Np
    particles = np.array([x, y, z, rps, indices]).T
    
    return particles


# calculate the interval of quiescence
def calc_interval_of_quiescence_dN_rng(rng, f_tot, dN):
    if dN == 1:
        rand_num = rng.uniform(0, 1)
        return -np.log(1 - rand_num) / f_tot
    else:
        rand_nums = rng.uniform(0, 1, dN)
        dts = -np.log(1 - rand_nums) / f_tot
        return np.sum(dts)


def calc_fencs_brownian_from_rps(rd, rps, T, viscosity, V):
    # use new equations
    k_B = 1.380649e-23  # Boltzmann constant in J/K
    Dp = k_B * T / (6 * np.pi * viscosity * rps)  # Stokes-Einstein equation for diffusion coefficient
    Dd = k_B * T / (6 * np.pi * viscosity * rd)  # Stokes-Einstein equation for diffusion coefficient of droplet
    fencs = 4 * np.pi * (Dp + Dd) * (rd + rps) / V  # Stokes-Einstein equation

    return fencs


def calc_fencs_brownian_from_rps_cap(rd, rps, lps, T, viscosity, V):
    # use new equations
    rps_eff = np.cbrt(rps**3 + 3.0/4.0 * rps**2 * (lps - 2 * rps))
    k_B = 1.380649e-23  # Boltzmann constant in J/K
    Dp = k_B * T / (6 * np.pi * viscosity * rps_eff)  # Stokes-Einstein equation for diffusion coefficient
    Dd = k_B * T / (6 * np.pi * viscosity * rd)  # Stokes-Einstein equation for diffusion coefficient of droplet
    fencs = 4 * np.pi * (Dp + Dd) * (rd + rps_eff) / V  # Stokes-Einstein equation

    return fencs

####################### SPHERICAL PARTICLES #######################
def calc_ldps(rps, ang_contact, rd):
    # Calculate the ldp for spherical particles
    rpbyrds = rps / rd
    betas = np.arctan(rpbyrds * np.sin(ang_contact) / (1.0 - rpbyrds * np.cos(ang_contact)))
    ldps = rd * np.cos(betas) - rps * np.cos(ang_contact + betas)

    return ldps

# generate the particles for adsorption
def generate_particle_sizes_sph_sph_poly_pt_rng(rng, Np, mu, sigma, distribution, rd, ang_contact, T, viscosity, V):
    # this is return rps and ldps, the loctions are unkonwn
    # generate the particle size distribution
    rps = generate_particle_size_distribution_rng(rng, Np, mu, sigma, distribution)
   
    ldps = calc_ldps(rps, ang_contact, rd)

    #
    fencs = calc_fencs_brownian_from_rps(rd, rps, T, viscosity, V)  # Stokes-Einstein equation
    # indices from 0 to Np-1
    indices = np.arange(Np)
    particles_size = np.array([rps, ldps, indices]).T
    
    return particles_size, fencs


def generate_a_particle_sph_sph_poly_from_rp_ldp_pt_rng(rng, rp, ldp, idx_time, idx_size):
    cos_theta = rng.uniform(-1, 1)
    theta = np.arccos(cos_theta)
    phi = rng.uniform(0, 2 * np.pi)
    x = ldp * np.cos(phi) * np.sin(theta)
    y = ldp * np.sin(phi) * np.sin(theta)
    z = ldp * np.cos(theta)
    
    #dt = calc_interval_of_quiescence(f_tot)
    # here idx is the idx of rp in particles_size
    return np.array([x, y, z, rp, idx_time, idx_size])


# generate Ne_sub particles for examination
def generate_particles_sph_sph_poly_from_rps_ldps_pt_rng(rng, rps, ldps, N_checked, idx_size_orig, idx_size):
    Np = len(rps)

    cos_theta = rng.uniform(-1, 1, Np)
    theta = np.arccos(cos_theta)
    phi = rng.uniform(0, 2 * np.pi, Np)

    x = ldps * np.cos(phi) * np.sin(theta)
    y = ldps * np.sin(phi) * np.sin(theta)
    z = ldps * np.cos(theta)

    idx_time = np.arange(1, Np+1) + N_checked
    particles = np.array([x, y, z, rps, idx_time, idx_size_orig, idx_size]).T
    
    return particles


################# CAPSULE-SHAPED PARTICLES ###################

def generate_particles_size_cap_sph_poly_compact_pt(rng, Np, distribution, mu, sigma, lpbydp, rd, ang_contact, T, viscosity, V):
    # this is return rps and ldps, the loctions are unkonwn
    # generate the particle size distribution
    lps = generate_particle_size_distribution_rng(rng, Np, mu, sigma, distribution)

    rps = lps / lpbydp / 2.0
   
    ldps = calc_ldps(rps, ang_contact, rd)

    fencs = calc_fencs_brownian_from_rps_cap(rd, rps, lps, T, viscosity, V)
    # indices from 0 to Np-1
    indices = np.arange(Np)
    particles_size = np.array([lps, rps, ldps, indices]).T
    
    return particles_size, fencs


def generate_one_capsule_particle_pt(rng, lp, rp, ldp, idx_time, idx_size):
    # generate the particle size distribution
    cos_theta = rng.uniform(-1, 1)
    theta = np.arccos(cos_theta)
    phi = rng.uniform(0, 2 * np.pi)
    #print(ldps)
    x = ldp * np.cos(phi) * np.sin(theta)
    y = ldp * np.sin(phi) * np.sin(theta)
    z = ldp * np.cos(theta)

    center = np.array([x, y, z])
    normal = center / np.linalg.norm(center)

    # Robust temps
    temp = np.array([0, 0, 1])
    if np.isclose(normal @ temp, 1.0, atol=1e-8):
        temp = np.array([1, 0, 0])

    # Tangents
    tangent1 = np.cross(normal, temp)
    tangent1 /= np.linalg.norm(tangent1)

    tangent2 = np.cross(normal, tangent1)
    tangent2 /= np.linalg.norm(tangent2)

    # Random directions in tangent plane
    angle = rng.uniform(0, 2 * np.pi)
    direction = np.cos(angle) * tangent1 + np.sin(angle) * tangent2
    direction /= np.linalg.norm(direction)

    # Capsule endpoints
    dl = (lp - 2 * rp) / 2.0

    A1s = center - direction * dl
    B1s = center + direction * dl

    particles = np.array([A1s[0], A1s[1], A1s[2], B1s[0], B1s[1], B1s[2], rp , lp, idx_time, idx_size])
    
    return particles


def check_if_a_capsule_overlaps_with_many_capsules(A1, B1, r1, A2s, B2s, r2s):
    # A1, B1: 1*3, are the points of the new capsule particle
    # r1: scalar, the radius of the cylinder
    # A2s, B2s: N*3, are the points of the existing capsule particles
    # r2s: N*1, the radius of the existing capsule particles

    d1 = B1 - A1 # (3, )
    d2s = B2s - A2s # (N, 3)
    r = A1 - A2s # (N, 3)e
    
    a = np.dot(d1, d1)  # a, scalar
    e = np.einsum('ij,ij->i', d2s, d2s)  # e, (N,)
    c = np.dot(d1, r.T)  # c, (N,)
    f = np.einsum('ij,ij->i', d2s, r)  # f, (N,)
    b = np.einsum('ij,j->i', d2s, d1)  # b, (N,)

    denom = a*e - b*b # a*e - b**2
    
    parallel = denom == 0

    s = np.where(
        ~parallel,
        (b * f - c * e) / denom,
        0.0
    )
    s = np.clip(s, 0.0, 1.0)

    # t = (b * s + f) / e, safe divide
    t = np.where(e > 0, (b * s + f) / e, 0.0)

    # Clamp t and adjust s again if needed
    t_clamped = np.clip(t, 0.0, 1.0)
    s = np.where(
        t < 0.0,
        np.clip(-c / a, 0.0, 1.0),
        np.where(
            t > 1.0,
            np.clip((b - c) / a, 0.0, 1.0),
            s
        )
    )
    t = t_clamped

    # Final closest points
    p1 = A1 + np.outer(s, d1)  # (N, 3)
    p2 = A2s + t[:, None] * d2s  # (N, 3)

    dist = np.linalg.norm(p1 - p2, axis=1)  # (N,)
    ifOverlap = np.any(dist < (r1 + r2s), axis=0)  # (N,)

    return ifOverlap


def generate_capsule_particles_pt(rng, lps, rps, ldps, N_checked, idx_size_orig, idx_size):
    # generate the particle size distribution
    Np = len(lps)

    cos_theta = rng.uniform(-1, 1, Np)
    theta = np.arccos(cos_theta)
    phi = rng.uniform(0, 2 * np.pi, Np)
    #print(ldps)
    x = ldps * np.cos(phi) * np.sin(theta)
    y = ldps * np.sin(phi) * np.sin(theta)
    z = ldps * np.cos(theta)

    centers = np.stack([x, y, z], axis=1)
    normals = centers / np.linalg.norm(centers, axis=1, keepdims=True)

    # Robust temps
    temps = np.tile(np.array([0, 0, 1]), (Np, 1))
    parallel_mask = np.isclose(normals @ np.array([0, 0, 1]), 1.0)
    temps[parallel_mask] = np.array([1, 0, 0])

    # Tangents
    tangent1s = np.cross(normals, temps)
    tangent1s /= np.linalg.norm(tangent1s, axis=1, keepdims=True)

    tangent2s = np.cross(normals, tangent1s)
    tangent2s /= np.linalg.norm(tangent2s, axis=1, keepdims=True)

    # Random directions in tangent plane
    angles = rng.uniform(0, 2 * np.pi, Np)
    directions = np.cos(angles)[:, None] * tangent1s + np.sin(angles)[:, None] * tangent2s
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    # Capsule endpoints
    dls = (lps - 2 * rps) / 2.0

    A1s = centers - directions * dls[:, np.newaxis]
    B1s = centers + directions * dls[:, np.newaxis]

    # Pack particle data
    indices = np.arange(1, Np+1) + N_checked

    particles = np.column_stack((A1s, B1s, rps , lps, indices, idx_size_orig, idx_size))
    
    return particles


def calc_S_cylinder(rd, rp, ldp, lh):
    # lp: length of the capsule
    # dp: diameter of the capsule
    # theta: contact angle of the center cross-section
    
    def func(x):

        rd_theta = rd * np.sin(x)
        phi_theta = 2.0 * np.arccos( (rd_theta**2 + ldp**2 - rp**2) / (2.0*rd_theta*ldp) )

        return 2.0 * rd**2 * np.sin(x) * phi_theta
    
    theta_cry = np.arccos(lh / rd)
    result, error = quad(func, theta_cry, np.pi/2)

    return result


def calc_S_sphere(rd, rp, ldp, lh):
    # lp: length of the capsule
    # dp: diameter of the capsule
    # theta: contact angle of the center cross-section
    
    def func(x):

        rp_theta = np.sqrt(rp**2 - (rd*np.cos(x) - lh)**2)
        rd_theta = rd * np.sin(x)
        phi_theta = 2.0 * np.arccos( (rd_theta**2 + ldp**2 - rp_theta**2) / (2.0*rd_theta*ldp) )

        return 2.0 * rd**2 * np.sin(x) * phi_theta
    
    ldpc = np.sqrt(ldp**2 + lh**2)
    theta_sph = np.pi / 2.0 - np.arctan(lh / ldp) - np.arccos((rd**2 + ldpc**2 - rp**2)/(2*rd*ldpc))
    theta_cry = np.arccos(lh / rd)
    result, error = quad(func, theta_sph, theta_cry)

    return result



def calc_coverage_of_single_sphere_particle(rd, rp, theta):
    rpbyrd = rp / rd
    beta = np.arctan(rpbyrd * np.sin(theta)/(1.0 - rpbyrd * np.cos(theta)))
    return np.sin(beta/2.0)**2


def calc_coverage_of_single_capsule_particle(rd, lp, dp, theta):
    # lp: length of the capsule
    # dp: diameter of the capsule
    # theta: contact angle of the center cross-section
    
    rp = dp / 2.0
    lh = (lp - dp) / 2.0

    beta = np.arctan(rp*np.sin(theta)/(rd- rp*np.cos(theta)))

    ldp = rd * np.cos(beta) - rp * np.cos(theta + beta)

    lh_crt = np.sqrt(rd**2 - (ldp - rp)**2)

    #print(f"lh = {lh}, lh_crt = {lh_crt}")

    if lh > lh_crt:
        # semisphere is outside the capsule
        #print(f"semisphere is outside the capsule, lh = {lh}, lh_crt = {lh_crt}")
        S_cylinder = calc_S_cylinder(rd, rp, ldp, lh_crt)
        S_semisphere = 0
    else:
        S_cylinder = calc_S_cylinder(rd, rp, ldp, lh)
        S_semisphere = calc_S_sphere(rd, rp, ldp, lh)
    
    coverage = (S_cylinder + S_semisphere) / (4 * np.pi * rd**2)

    return coverage

def calc_coverage_of_capsule_particles(rd, lps, rps, ang_contact):
    # lps: length of the capsule
    # rps: diameter of the capsule
    # ang_contact: contact angle of the center cross-section
    
    lhs = (lps - 2.0 * rps) / 2.0

    rpsbyrd = rps/rd
    betas = np.arctan(rpsbyrd * np.sin(ang_contact)/(1.0 - rpsbyrd * np.cos(ang_contact)))
    ldps = rd * np.cos(betas) - rps * np.cos(ang_contact + betas)

    lh_crts = np.sqrt(rd**2 - (ldps - rps)**2)

    # Initialize arrays for S_cylinder and S_semisphere
    S_cylinder = np.zeros(lhs.shape)
    S_semisphere = np.zeros(lhs.shape)

    # Perform element-wise comparison and calculations
    for i in range(len(lhs)):
        if lhs[i] > lh_crts[i]:
            # semisphere is outside the capsule
            S_cylinder[i] = calc_S_cylinder(rd, rps[i], ldps[i], lh_crts[i])
            S_semisphere[i] = 0
        else:
            S_cylinder[i] = calc_S_cylinder(rd, rps[i], ldps[i], lhs[i])
            S_semisphere[i] = calc_S_sphere(rd, rps[i], ldps[i], lhs[i])

    # Calculate coverage element-wise
    coverage = (S_cylinder + S_semisphere) / (4 * np.pi * rd**2)

    return coverage

########################### VOXEL METHODS ####################

# get data file names to process
def get_data_file_names(data_loc, particle_loc, jamming_loc):
    
    file_names = os.listdir(data_loc)
    data_names = sorted([file for file in file_names if file.startswith("data") and file.endswith(".csv")])

    file_names = os.listdir(particle_loc)
    particle_names = sorted([file for file in file_names if file.startswith("particles_size_left") and file.endswith(".npz")])

    processed_file_names = os.listdir(jamming_loc)
    processed_data_names = sorted([file for file in processed_file_names if file.startswith("data") and file.endswith(".csv")])
    '''
    processed_idxes = []
    for idx, data_name in enumerate(processed_data_names):
        if data_name in data_names:
            processed_idxes.append(idx)
            #data_names.remove(data_name)
            print(f"Remove {data_name} from the list")

    for i in sorted(processed_idxes, reverse=True):
        del data_names[i]
        del particle_names[i]
    '''

    for f in processed_data_names:
        if f in data_names:
            data_names.remove(f)
            print(f"Remove {f} from the list")
            particle_names.remove(f.replace("data", "particles_size_left").replace(".csv", ".npz"))

    # check
    for data_name, particle_name in zip(data_names, particle_names):
        if data_name[-7:-4] != particle_name[-7:-4]:
            raise ValueError(f"data_name: {data_name}, particle_name: {particle_name} are not matched!")
        
    if len(data_names) != len(particle_names):
        raise ValueError(f"data_names and particle_names are not matched! {len(data_names)} != {len(particle_names)}")
    
    return data_names, particle_names


# generate 2D grids
def generate_voxels_grid_sph(N_theta, N_phi):
    # this is to generate the grid for the voxels of the sphere
    # it has 2 elements, theta and phi
    N_theta = int(N_theta)
    N_phi = int(N_phi)

    cos_theta = np.linspace(1, -1, N_theta+1)
    theta = np.arccos(cos_theta)
    phi = np.linspace(0, 2 * np.pi, N_phi+1)

    Theta, Phi = np.meshgrid(theta, phi, indexing='ij')

    grids = np.vstack([Theta.ravel(), Phi.ravel()]).T  # (m+1)*(n+1) x 2

    voxels = []
    for i in range(N_theta):
        for j in range(N_phi):
            c1 = (i+1) * (N_phi+1) + j
            c2 = c1 + 1
            c3 = c2 - (N_phi+1)
            c4 = c3 - 1
            voxels.append([c1, c2, c3, c4])

    return grids, np.array(voxels)


# this is to calculate cos_ets_ts
def calc_cos_eta_ts_for_voxles_sph(rp2, rps1, ldps1, ang_contact, rd):
    ldp2 = calc_ldps(rp2, ang_contact, rd)
    cos_eta_ts = (ldps1**2 + ldp2**2 - (rps1 + rp2)**2) / (2 * ldps1 * ldp2)
   
    return cos_eta_ts


# convert grids from spherical to cartesian coordinates
def grids_from_sph_to_cart(grids):

    grids_cart = np.array([np.sin(grids[:,0]) * np.cos(grids[:,1]), np.sin(grids[:,0]) * np.sin(grids[:,1]), np.cos(grids[:,0])]).T

    return grids_cart


# this is to get the indices of the voxels to remove and not split
# this is for 2D
# this is the batch version
def get_voxels_indices_to_remove_and_not_split_tree2_sph_batch(grids, voxels, positions, cos_eta_ts, rd, r_limit, batch_size_positions=1000):
    # step 1 get grids in cartesian, Ng*3
    grids_cart = rd * grids_from_sph_to_cart(grids)

    # step 2 get the tree
    tree = cKDTree(grids_cart)

    # perform in batch
    # define the inside_mask
    inside_mask = []
    outside_mask = []
    for idx in range(0, positions.shape[0], batch_size_positions):
        # get the batch
        positions_batch = positions[idx:idx+batch_size_positions]

        neighbors = tree.query_ball_point(positions_batch, r_limit)

        bool_inside_array = np.zeros((len(grids_cart), len(positions_batch)), dtype=bool)

        for i, grid_indices in enumerate(neighbors):
            if not grid_indices:
                continue

            grid_subset = grids_cart[grid_indices]

            pos_point = positions_batch[i]

            prod = np.dot(grid_subset, pos_point) 

            norm_grid = np.linalg.norm(grid_subset, axis=1)  

            norm_pos = np.linalg.norm(pos_point) 

            cos_etas = prod / (norm_grid * norm_pos)

            bool_inside_array[grid_indices, i] = cos_etas > cos_eta_ts[i+idx]

        bool_voxel_inside = bool_inside_array[voxels]

        inside_mask_batch = np.any(np.all(bool_voxel_inside, axis=1), axis=1)

        inside_mask.append(inside_mask_batch)

        bool_voxel_outside = np.logical_not(bool_voxel_inside)
        outside_mask_batch = np.all(np.all(bool_voxel_outside, axis=1), axis=1)
        outside_mask.append(outside_mask_batch)

    inside_mask = np.column_stack(inside_mask)
    outside_mask = np.column_stack(outside_mask)
    inside_mask_final = np.any(inside_mask, axis=1)
    outside_mask_final = np.all(outside_mask, axis=1)

    return np.where(inside_mask_final)[0], np.where(outside_mask_final)[0]


def get_voxels_indices_to_remove_and_not_split_tree2_sph(grids, voxels, positions, cos_eta_ts, rd, r_limit):
    # this is to get the indices of the voxels to remove and not split
    # this is for 2D

    # step 1 get grids in cartesian, Ng*3
    grids_cart = rd * grids_from_sph_to_cart(grids)

    # step 2 get the tree
    tree = cKDTree(grids_cart)

    #step 3 get the neighbors, Np*Npg
    neighbors = tree.query_ball_point(positions, r_limit)

    # Ng*Np
    bool_inside_array = np.zeros((len(grids_cart), len(positions)), dtype=bool)

    for i, grid_indices in enumerate(neighbors):
        if not grid_indices: 
            continue

        grid_subset = grids_cart[grid_indices]

        pos_point = positions[i]

        prod = np.dot(grid_subset, pos_point)  

        norm_grid = np.linalg.norm(grid_subset, axis=1)  
        norm_pos = np.linalg.norm(pos_point)  

        cos_etas = prod / (norm_grid * norm_pos)

        bool_inside_array[grid_indices, i] = cos_etas > cos_eta_ts[i]

    bool_voxel_inside = bool_inside_array[voxels]

    inside_mask = np.any(np.all(bool_voxel_inside, axis=1), axis=1)

    bool_voxel_outside = np.logical_not(bool_voxel_inside)

    outside_mask = np.all(np.all(bool_voxel_outside, axis=1), axis=1)
  
    return np.where(inside_mask)[0], np.where(outside_mask)[0]


def get_indices_to_split_from_indices_not_split(N_voxels, indices_to_remove, indices_not_split):
    '''
    this is to get the indices to split from the indices not split
    since we have to remove first, then split, so we have to update the indices
    - N_voxels: the number of voxels
    - indices_to_remove: the indices to remove
    - indices_not_split: the indices not split
    '''
    mask = np.ones(N_voxels, dtype=bool)  # 创建一个全 True 的 mask
    mask[indices_to_remove] = False  # 将要删除的行设为 False

    # 找出原始索引中，哪些行被保留，并计算新的索引
    remaining_indices = np.where(mask)[0]  # 获取删除后剩下的行索引
    updated_indices_not_split = [np.where(remaining_indices == idx)[0][0] for idx in indices_not_split]

    updated_all_indices = list(range(N_voxels-len(indices_to_remove)))  # 所有剩余的行索引
    indices_to_split = list(set(updated_all_indices) - set(updated_indices_not_split))  # 计算补集

    return np.array(indices_to_split)


def remove_by_indices_voxels_grid_sph(grids, voxels, voxels_indices_to_remove):
    # remove the voxel
    # voxels_indices_to_remove is the index of the voxel to remove
    if len(voxels_indices_to_remove) == 0:
        return grids, voxels
    elif len(voxels_indices_to_remove) == len(voxels):
        return np.array([]), np.array([])
    else:
        # remove the voxel
        voxels = np.delete(voxels, voxels_indices_to_remove, axis=0)
        # 找到仍在使用的网格点
        used_indices = np.unique(voxels)

        # 旧索引到新索引的映射
        index_map = {old_idx: new_idx for new_idx, old_idx in enumerate(used_indices)}

        # 更新 voxels 索引
        voxels = np.vectorize(index_map.get)(voxels)

        # 更新 grids
        grids = grids[used_indices]

        return grids, voxels


def split_voxels_grid_sph(grids, voxels, voxels_indices_to_split):
    # split the voxel into 4 subvoxels
    # voxel_to_split is the index of the voxel to split
    # split the voxel into 4 subvoxels
    # 记录新 voxels
    new_voxels = []
    new_points = []
    point_index_map = {}

    # 遍历 voxels
    for i, voxel in enumerate(voxels):
        if i not in voxels_indices_to_split:
            new_voxels.append(voxel)  # 不分裂的 voxel 直接保留
            continue

        # 获取原始 voxel 的 4 个角点索引
        i1, i2, i3, i4 = voxel

        # 计算中点坐标（如果已存在则复用索引）
        def get_or_add_point(p1, p2):
            mid_point = (grids[p1] + grids[p2]) / 2
            mid_tuple = tuple(mid_point)
            if mid_tuple not in point_index_map:
                new_points.append(mid_point)
                point_index_map[mid_tuple] = len(grids) + len(new_points) - 1
            return point_index_map[mid_tuple]

        m1 = get_or_add_point(i1, i2)
        m2 = get_or_add_point(i2, i3)
        m3 = get_or_add_point(i3, i4)
        m4 = get_or_add_point(i4, i1)
        c = get_or_add_point(i1, i3)

        # 添加新的子 voxels
        new_voxels.append([i1, m1, c, m4])
        new_voxels.append([m1, i2, m2, c])
        new_voxels.append([c, m2, i3, m3])
        new_voxels.append([m4, c, m3, i4])

    # 更新 grids
    grids = np.vstack([grids, new_points])  # 添加新点
    voxels = np.array(new_voxels)  # 更新 voxels

    return grids, voxels


# this is to check and refine 2d grids
def voxel_check_sph_batch(grids, voxels, positions, rps1, ldps1, rp2, ang_contact, rd, r_limit, N_2D_check=10, ifBatch=False, batch_size_positions=1000):
    # this is to perform a 2D check to provide initial grids for 3D check
    # step 1. calculate ang_limit
    cos_eta_ts = calc_cos_eta_ts_for_voxles_sph(rp2, rps1, ldps1, ang_contact, rd)

    # step 2. do N_2D_check
    for i in range(N_2D_check):
        # get indices to remove and not split
        print(f"i: {i}, N_grids: {len(grids)}, N_voxels: {len(voxels)}")
        if ifBatch:
            indices_to_remove, indices_not_split = get_voxels_indices_to_remove_and_not_split_tree2_sph_batch(grids, voxels, positions, cos_eta_ts, rd, r_limit, batch_size_positions)
        else:
            indices_to_remove, indices_not_split = get_voxels_indices_to_remove_and_not_split_tree2_sph(grids, voxels, positions, cos_eta_ts, rd, r_limit)
        #print(i, len(indices_to_remove), len(indices_not_split))
        # get indices_to split
        indices_to_split = get_indices_to_split_from_indices_not_split(len(voxels), indices_to_remove, indices_not_split)

        # remove the voxels
        grids, voxels = remove_by_indices_voxels_grid_sph(grids, voxels, indices_to_remove)

        N_voxels = len(voxels)

        if N_voxels == 0:
            break

        # do the split
        grids, voxels = split_voxels_grid_sph(grids, voxels, indices_to_split)

    # one more remove
    if N_voxels > 0:
        if ifBatch:
            indices_to_remove, indices_not_split = get_voxels_indices_to_remove_and_not_split_tree2_sph_batch(grids, voxels, positions, cos_eta_ts, rd, r_limit, batch_size_positions)
        else:
            indices_to_remove, indices_not_split = get_voxels_indices_to_remove_and_not_split_tree2_sph(grids, voxels, positions, cos_eta_ts, rd, r_limit)

        grids, voxels = remove_by_indices_voxels_grid_sph(grids, voxels, indices_to_remove)  

    return grids, voxels



# 
def generate_voxels_grid_sph_gsv_from_sph_geom(voxels, N_size, s_min, s_max):
    sizes = np.geomspace(s_min, s_max, N_size+1)

    voxels_3d = []
    for voxel in voxels:
        for i in range(N_size):
            voxels_3d.append([voxel[0], voxel[1], voxel[2], voxel[3], i, i+1])

    return sizes, np.array(voxels_3d)


def split_voxels_grid_sph_gsv(grids, sizes, voxels, voxels_indices_to_split):
    # split the voxel into 4 subvoxels
    # voxel_to_split is the index of the voxel to split
    # split the voxel into 4 subvoxels
    # 记录新 voxels
    new_voxels = []
    new_points = []
    new_sizes = []
    point_index_map = {}
    #size_index_map = {}

    # 遍历 voxels
    for i, voxel in enumerate(voxels):
        if i not in voxels_indices_to_split:
            new_voxels.append(voxel)  # 不分裂的 voxel 直接保留
            continue

        # 获取原始 voxel 的 4 个角点索引
        i1, i2, i3, i4, s5, s6 = voxel

        # 计算中点坐标（如果已存在则复用索引）
        def get_or_add_point(p1, p2):
            mid_point = (grids[p1] + grids[p2]) / 2
            mid_tuple = tuple(mid_point)
            if mid_tuple not in point_index_map:
                new_points.append(mid_point)
                point_index_map[mid_tuple] = len(grids) + len(new_points) - 1
            return point_index_map[mid_tuple]
        
        def get_or_add_size(s1, s2):
            mid_size = (sizes[s1] + sizes[s2]) / 2
            if mid_size not in new_sizes:
                new_sizes.append(mid_size)
            return new_sizes.index(mid_size) + len(sizes)

        m1 = get_or_add_point(i1, i2)
        m2 = get_or_add_point(i2, i3)
        m3 = get_or_add_point(i3, i4)
        m4 = get_or_add_point(i4, i1)
        c = get_or_add_point(i1, i3)
        sc = get_or_add_size(s5, s6)

        # 添加新的子 voxels
        new_voxels.append([i1, m1, c, m4, s5, sc])
        new_voxels.append([m1, i2, m2, c, s5, sc])
        new_voxels.append([c, m2, i3, m3, s5, sc])
        new_voxels.append([m4, c, m3, i4, s5, sc])
        new_voxels.append([i1, m1, c, m4, sc, s6])
        new_voxels.append([m1, i2, m2, c, sc, s6])
        new_voxels.append([c, m2, i3, m3, sc, s6])
        new_voxels.append([m4, c, m3, i4, sc, s6])

    # 更新 grids
    grids = np.vstack([grids, new_points])  # 添加新点
    sizes = sizes = np.append(sizes, new_sizes)
    voxels = np.array(new_voxels)  # 更新 voxels

    return grids, sizes, voxels


def get_voxels_indices_to_remove_and_not_split_tree2_gsv_batch(grids, sizes, voxels, positions, rps1, ldps1, ang_contact, rd, r_limit, batch_size_positions=1000):
    '''
    this is to get the indices to remove the full voxels, those completely within the exclusion zone of a attached particle
    this uses the cKDTree for the search
    and to get the indices of voxels that are completely outside the exclusion zone, whose voxels don't need to be split
    variables
    - grids: the grids of the voxels, Ng*2, (theta, phi)
    - sizes: the sizes of the voxels, Ns*1
    - voxels: the voxels, Nv*6, the indices of the grids and sizes, 4+2
    - positions: the positions of the attached particles, Np*3, (x, y, z)
    - rps1: the radius of the attached particles, Np*1
    - ldps1: the ldp of the attached particles, Np*1
    - ang_contact: the contact angle, scalar
    - rd: the radius of the droplet, scalar
    - r_limit: the limit of the distance between the grids and the positions, this is used in tree search
    '''
    # step 1: calculate cos_eta_t, Np*Ns
    cos_eta_t = calc_cos_eta_ts_for_voxles_gsv(sizes, rps1, ldps1, ang_contact, rd)
   
    grids_cart = rd * grids_from_sph_to_cart(grids)

    # Step 3: 构建 KDTree, tree of the grids of voxels
    tree = cKDTree(grids_cart)

    inside_mask = []
    outside_mask = []
    for idx in range(0, positions.shape[0], batch_size_positions):
        # get the batch
        positions_batch = positions[idx:idx+batch_size_positions]

        # step 3 get the neighbors, Np_batch*Npg
        neighbors = tree.query_ball_point(positions_batch, r_limit)
    
        bool_inside_array = np.zeros((len(grids_cart), len(positions_batch), len(sizes)), dtype=bool)

        for i, grid_indices in enumerate(neighbors):
            if not grid_indices:  # 如果没有找到附近的 grid 点，则跳过
                continue

            grid_subset = grids_cart[grid_indices]
            # size of pos_point is 3
            pos_point = positions_batch[i]

            prod = np.dot(grid_subset, pos_point)  # (1, 3) @ (M', 3).T -> (M',)

            norm_grid = np.linalg.norm(grid_subset, axis=1)  # 标量
            # scalar
            norm_pos = np.linalg.norm(pos_point)  # (M',)

            # Npg * 1
            cos_eta = prod / (norm_grid * norm_pos)

            # so we use cos_eta > cos_eta_t
            bool_inside_array[grid_indices, i] = cos_eta[:, None] > cos_eta_t[i+idx]

        ns_indices = voxels[:, 4:]  # Shape: (Nv, 2)
        ns_indices = ns_indices[:, np.newaxis, np.newaxis, :]  # Shape: (Nv, 1, 1, 2)

        bool_voxel_inside = np.take_along_axis(bool_inside_array[voxels[:, :4]], ns_indices, axis=-1)

        inside_mask_batch = np.any(np.all(np.all(bool_voxel_inside, axis=3), axis=1), axis=1)
        inside_mask.append(inside_mask_batch)

        bool_voxel_outside = np.logical_not(bool_voxel_inside)
        outside_mask_batch = np.all(np.all(np.all(bool_voxel_outside, axis=3), axis=1), axis=1)
        outside_mask.append(outside_mask_batch)

    inside_mask = np.column_stack(inside_mask)
    outside_mask = np.column_stack(outside_mask)
    inside_mask_final = np.any(inside_mask, axis=1)
    outside_mask_final = np.all(outside_mask, axis=1)
  
    return np.where(inside_mask_final)[0], np.where(outside_mask_final)[0]


def remove_by_indices_voxels_grid_sph_gsv(grids, sizes, voxels, voxels_indices_to_remove):
    """
    Remove voxels by index while updating the grids and sizes arrays.
    
    Parameters:
    - grids: (N, 3) array of grid points.
    - sizes: (M,) array of size values.
    - voxels: (K, 6) array where first 4 cols are grid indices, last 2 are size indices.
    - voxels_indices_to_remove: List of voxel indices to remove.
    
    Returns:
    - Updated grids, sizes, and voxels.
    """

    if len(voxels_indices_to_remove) == 0:
        return grids, sizes, voxels
    elif len(voxels_indices_to_remove) == len(voxels):
        return np.array([]), np.array([]), np.array([])

    # Remove the specified voxels
    voxels = np.delete(voxels, voxels_indices_to_remove, axis=0)

    # Find unique indices that are still in use
    used_grids_indices = np.unique(voxels[:, :4])  # First 4 cols: grid points
    used_sizes_indices = np.unique(voxels[:, 4:6])  # Last 2 cols: sizes
    # Map old indices to new compact indices
    index_grids_map = {old_idx: new_idx for new_idx, old_idx in enumerate(used_grids_indices)}
    index_sizes_map = {old_idx: new_idx for new_idx, old_idx in enumerate(used_sizes_indices)}

    # Update voxel indices
    voxels[:, :4] = np.vectorize(index_grids_map.get)(voxels[:, :4])
    voxels[:, 4:6] = np.vectorize(index_sizes_map.get)(voxels[:, 4:6])

    # Update grids and sizes to only include used entries
    grids = grids[used_grids_indices]
    sizes = sizes[used_sizes_indices]

    return grids, sizes, voxels


def calc_cos_eta_ts_for_voxles_gsv(sizes, rps1, ldps1, ang_contact, rd):
    '''
    this is to calculate eta_t for voxels
    Input:
    - sizes: the sizes of the voxels, Ns*1
    - rps1: the radius of the attached particles, Np*1
    - ldps1: the ldp of the attached particles, Np*1
    - ang_contact: the contact angle, scalar
    - rd: the radius of the droplet, scalar
    Outpu:
    - cos_eta_t: the cos of eta_t, Np*Ns, rather than eta_t
    '''
    ldps2 = calc_ldps(sizes, ang_contact, rd)
    cos_eta_ts = (ldps1[:, None]**2 + ldps2[None, :]**2 - (rps1[:, None] + sizes[None, :])**2) / (2 * ldps1[:, None] * ldps2[None, :])

    return cos_eta_ts


def get_voxels_indices_to_remove_and_not_split_tree2_gsv(grids, sizes, voxels, positions, rps1, ldps1, ang_contact, rd, r_limit):
    '''
    this is to get the indices to remove the full voxels, those completely within the exclusion zone of a attached particle
    this uses the cKDTree for the search
    and to get the indices of voxels that are completely outside the exclusion zone, whose voxels don't need to be split
    variables
    - grids: the grids of the voxels, Ng*2, (theta, phi)
    - sizes: the sizes of the voxels, Ns*1
    - voxels: the voxels, Nv*6, the indices of the grids and sizes, 4+2
    - positions: the positions of the attached particles, Np*3, (x, y, z)
    - rps1: the radius of the attached particles, Np*1
    - ldps1: the ldp of the attached particles, Np*1
    - ang_contact: the contact angle, scalar
    - rd: the radius of the droplet, scalar
    - r_limit: the limit of the distance between the grids and the positions, this is used in tree search
    '''
    # step 1: calculate cos_eta_t, Np*Ns
    # step 1: calculate cos_eta_t, Np*Ns
    cos_eta_t = calc_cos_eta_ts_for_voxles_gsv(sizes, rps1, ldps1, ang_contact, rd)
    #print(cos_eta_t.shape)
    #print("cos_eta_t[0, 1], cos_eta_t[1, 0]: ", cos_eta_t[0, 1], cos_eta_t[0, 2])
    # Step 2: 转换 grid 到笛卡尔坐标 from shperical coordinates, Ng*3, (x, y, z), multiply rd to get the real position for tree search
    grids_cart = rd * grids_from_sph_to_cart(grids)

    # Step 3: 构建 KDTree, tree of the grids of voxels
    tree = cKDTree(grids_cart)

    # Step 4: 查询每个 position 点 r 范围内的 grid 点索引
    # size is Np*m, m is the number of grids
    neighbors = tree.query_ball_point(positions, r_limit)  # list of lists, 每个 grid 对应的 positions 索引
    
    bool_inside_array = np.zeros((len(grids_cart), len(positions), len(sizes)), dtype=bool)
    #bool_outside_array = np.full((len(grids_cart), len(positions), len(sizes)), True, dtype=bool)

    #print("bool_inside array before: ", bool_inside_array.shape)

    for i, grid_indices in enumerate(neighbors):
        if not grid_indices:  # 如果没有找到附近的 grid 点，则跳过
            continue

        # 取出 grid 点和附近的 positions
        # Npg, means there are Npg grids point near the position i
        # so the size of the grid_subset is Npg*3
        grid_subset = grids_cart[grid_indices]
        # size of pos_point is 3
        pos_point = positions[i]

        # 计算点积
        # p*3 * 3*1 
        prod = np.dot(grid_subset, pos_point)  # (1, 3) @ (M', 3).T -> (M',)

        # 计算范数
        # Npg*1
        norm_grid = np.linalg.norm(grid_subset, axis=1)  # 标量
        # scalar
        norm_pos = np.linalg.norm(pos_point)  # (M',)

        # 计算 cos(theta)
        # Npg * 1
        cos_eta = prod / (norm_grid * norm_pos)
        # arccos mono decreasing, so if eta < eta_t, then cos_eta > cos_eta_t
        # so we use cos_eta > cos_eta_t
        bool_inside_array[grid_indices, i] = cos_eta[:, None] > cos_eta_t[i]
        #bool_outside_array[grid_indices, i] = cos_eta[:, None] < cos_eta_t[i]

    #bool_outside_array = np.logical_not(bool_inside_array)
    #ng_indices = voxels[:, :4]  # Shape: (Nv, 4)
    ns_indices = voxels[:, 4:]  # Shape: (Nv, 2)
    #print(ng_indices.shape)
    #print(ns_indices.shape)
    # Expand dimensions for broadcasting
    #ng_indices = ng_indices[:, :, np.newaxis, np.newaxis]  # Shape: (Nv, 4, 1, 1)
    ns_indices = ns_indices[:, np.newaxis, np.newaxis, :]  # Shape: (Nv, 1, 1, 2)

    bool_voxel_inside = np.take_along_axis(bool_inside_array[voxels[:, :4]], ns_indices, axis=-1)
    #bool_voxel_outside = np.take_along_axis(bool_outside_array[voxels[:, :4]], ns_indices, axis=-1)

    inside_mask = np.any(np.all(np.all(bool_voxel_inside, axis=3), axis=1), axis=1)

    bool_voxel_outside = np.logical_not(bool_voxel_inside)
    outside_mask = np.all(np.all(np.all(bool_voxel_outside, axis=3), axis=1), axis=1)
  
    return np.where(inside_mask)[0], np.where(outside_mask)[0]



def remove_voxels_tree2_gsv_batch(grids, sizes, voxels, positions, rps1, ldps1, ang_contact, rd, r_limit, ifBatch=False, batch_size_positions=1000):
    '''
    this is to remove the voxels that are completely within the exclusion zone of a attached particle
    this uses the cKDTree for the search
    variables
    - grids: the grids of the voxels, Ng*2, (theta, phi)
    - sizes: the sizes of the voxels, Ns*1
    - voxels: the voxels, Nv*6, the indices of the grids and sizes, 4+2
    - positions: the positions of the attached particles, Np*3, (x, y, z)
    - rps1: the radius of the attached particles, Np*1
    - ldps1: the ldp of the attached particles, Np*1
    - ang_contact: the contact angle, scalar
    - rd: the radius of the droplet, scalar
    - r_limit: the limit of the distance between the grids and the positions, this is used in tree search
    '''

    if ifBatch:
        indices_to_remove, indices_not_split = get_voxels_indices_to_remove_and_not_split_tree2_gsv_batch(grids, sizes, voxels, positions, rps1, ldps1, ang_contact, rd, r_limit, batch_size_positions)
    else:
        indices_to_remove, indices_not_split = get_voxels_indices_to_remove_and_not_split_tree2_gsv(grids, sizes, voxels, positions, rps1, ldps1, ang_contact, rd, r_limit)

    # remove voxels
    grids_2, sizes_2, voxels_2 = remove_by_indices_voxels_grid_sph_gsv(grids, sizes, voxels, indices_to_remove)

    return grids_2, sizes_2, voxels_2


def filter_voxels_accroding_to_finite_particles(sizes, voxels, particles, batch_size=5000):
    particles_sorted = np.sort(particles)
    voxel_indices = []

    num_voxels = voxels.shape[0]
    num_batches = (num_voxels + batch_size - 1) // batch_size

    for i in range(num_batches):
        start = i * batch_size
        end = min((i + 1) * batch_size, num_voxels)

        batch_voxels = voxels[start:end]
        lower_bounds = sizes[batch_voxels[:, 4]]
        upper_bounds = sizes[batch_voxels[:, 5]]

        left_indices = np.searchsorted(particles_sorted, lower_bounds, side='left')
        right_indices = np.searchsorted(particles_sorted, upper_bounds, side='right')

        num_in_range = right_indices - left_indices

        # 找出该 batch 中符合条件的 voxel 索引（相对本批次）
        batch_valid = np.where(num_in_range == 0)[0]

        # 转为全局索引
        voxel_indices.extend((batch_valid + start).tolist())

    return np.array(voxel_indices)