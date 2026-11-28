# =========================================================================== #
"""
Authors: Hugh Randall

Description: This file stores many analysis functions helpful in my 2pcf multipoles analysis. 
"""
# =========================================================================== #
import numpy as np
import pandas as pd
import os
from scipy.optimize import curve_fit
from scipy.special import legendre
import healpy as hp
from tqdm import tqdm

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table,vstack
from cosmoprimo import *
from regressis import footprint

def combine_xi(W1, W2, B1, B2):
    return (W1+W2)/(B1+B2)

def combine_caps(tabs):
    # print(tabs)
    tot = Table([tabs[0]['s'],
                 combine_xi(tabs[0]['W0'], tabs[1]['W0'], tabs[0]['B'], tabs[1]['B']), # combine_error(sgc['B'], ngc['B']),
                 combine_xi(tabs[0]['W2'], tabs[1]['W2'], tabs[0]['B'], tabs[1]['B']), # combine_error(sgc['B'], ngc['B']),
                 combine_xi(tabs[0]['W4'], tabs[1]['W4'], tabs[0]['B'], tabs[1]['B'])], # combine_error(sgc['B'], ngc['B'])],
                 names = ('s', 'xi0', 'xi2', 'xi4'))
    # print()
    # print()
    # print()
    return tot

def combine_caps_ell(tabs):
    # print(tabs)
    tot = Table([tabs[0]['s'],
                 combine_xi(tabs[0]['W0'], tabs[1]['W0'], tabs[0]['Bw0'], tabs[1]['Bw0']), # combine_error(sgc['B'], ngc['B']),
                 combine_xi(tabs[0]['W2'], tabs[1]['W2'], tabs[0]['Bw2'], tabs[1]['Bw2']), # combine_error(sgc['B'], ngc['B']),
                 combine_xi(tabs[0]['W4'], tabs[1]['W4'], tabs[0]['Bw4'], tabs[1]['Bw4'])], # combine_error(sgc['B'], ngc['B'])],
                 names = ('s', 'xi0', 'xi2', 'xi4'))
    # print()
    # print()
    # print()
    return tot

def combine_caps_obsvec_poles(tabs):
    # print(tabs)
    ells = [0,2,4]
    tots = []

    for ell in ells:
        tabs_temp = [tab[tab['term']==f'xi{ell}'] for tab in tabs]
    
        tot = Table([tabs_temp[0]['s'],
                     tabs_temp[0]['term'],
                     combine_xi(tabs_temp[0][f'W{ell}'], tabs_temp[1][f'W{ell}'], tabs_temp[0]['B'], tabs_temp[1]['B'])], # combine_error(sgc['B'], ngc['B']),
                     names = ('s', 'term', 'obs'))
        tots.append(tot)
    out = vstack(tots)
    return out

def combine_caps_obsvec_poles_OQE(tabs):
    # print(tabs)
    ells = [0,2,4]
    tots = []

    for ell in ells:
        tabs_temp = [tab[tab['term']==f'xi{ell}'] for tab in tabs]
    
        tot = Table([tabs_temp[0]['s'],
                     tabs_temp[0]['term'],
                     combine_xi(tabs_temp[0][f'W{ell}'], tabs_temp[1][f'W{ell}'], tabs_temp[0][f'Bw{ell}'], tabs_temp[1][f'Bw{ell}'])], # combine_error(sgc['B'], ngc['B']),
                     names = ('s', 'term', 'obs'))
        tots.append(tot)
    out = vstack(tots)
    return out

def combine_scales(corr_path, corr_file, cfg_files):
    tabs_list = []
    for cfg_file in cfg_files:
        # print(corr_path+corr_file.format(cfg_file.split('.')[0]))
        tab = Table.read(corr_path+corr_file.format(cfg_file.split('.')[0]), format='fits')
        tabs_list.append(tab)
    tot = vstack(tabs_list, metadata_conflicts='silent')
    # print(tot)
    return tot

def combine_caps_scales(corr_path, ngc_file, sgc_file, cfg_files):
    ngc = combine_scales(corr_path, ngc_file, cfg_files)
    sgc = combine_scales(corr_path, sgc_file, cfg_files)
    tot = combine_caps([ngc,sgc])
    return tot

def combine_caps_scales_ell(corr_path, ngc_file, sgc_file, cfg_files):
    ngc = combine_scales(corr_path, ngc_file, cfg_files)
    sgc = combine_scales(corr_path, sgc_file, cfg_files)
    tot = combine_caps_ell([ngc,sgc])
    return tot

def data_3d_and_mu(corr_list):
    data_3d = [x[['s', 'xi0', 'xi2', 'xi4']].to_pandas().to_numpy() for x in corr_list]
    data_3d = np.array(data_3d)
    print(f'data_3d.shape = {data_3d.shape}')

    s = data_3d[0,:,0]
    num_s_bins = len(s)
    mu = []
    for j in range(num_s_bins):
        mu.append([data_3d[:,j,1].mean(), data_3d[:,j,2].mean(), data_3d[:,j,3].mean()])
    mu = np.array(mu)
    print(f'mu.shape = {mu.shape}')
    
    # Save average abacus mock vector (as a pandas dataframe)
    mus_tab = Table()
    mus_tab['s'] = s
    mus_tab['xi0'], mus_tab['xi2'], mus_tab['xi4'] = mu[:,0], mu[:,1], mu[:,2]
    return data_3d, mus_tab

def data_3d_to_cov(data_3d):
    num_mocks = data_3d.shape[0]
    num_s_bins = data_3d.shape[1]
    num_terms = data_3d.shape[2]-1
    data_for_cov = np.zeros((num_s_bins*num_terms, num_mocks))
    for m in range(num_mocks):
        to_concatenate = [data_3d[m,:,i+1] for i in range(num_terms)]
        obs_vec = np.concatenate(to_concatenate)
        data_for_cov[:,m] = obs_vec
    cov_np = np.cov(data_for_cov)
    corr_np = np.corrcoef(data_for_cov)
    return cov_np, corr_np

def data_3d_and_mu_obsvec_poles(corr_list):
    terms = list(corr_list[0]['term'])
    data_3d = [x[['s','obs']].to_pandas().to_numpy() for x in corr_list]
    data_3d = np.array(data_3d)

    s = np.asarray(data_3d[0,:,0], dtype=float)
    mu = np.asarray(np.mean(data_3d[:,:,1], axis=0), dtype=float)
    
    # Save average abacus mock vector (as a pandas dataframe)
    mus_tab = Table(names=['s', 'term', 'obs'], 
                    data=[s, terms, mu])
    
    return data_3d, mus_tab

def data_3d_to_cov_obsvec_poles(data_3d):
    num_mocks = data_3d.shape[0]
    num_s_bins = data_3d.shape[1]
    data_for_cov = data_3d[:,:,1].T
    cov_np = np.cov(data_for_cov)
    corr_np = np.corrcoef(data_for_cov)
    return cov_np, corr_np

def my_linear_func(x, c1):
    poly = c1*x
    return poly
    
def my_quad_func(x, c1, c2):
    poly = c2*x**2 + c1*x
    return poly
    
def compute_quad_fits_png(obs, outfile, outpath, ref_val=0, return_copy=False, analytic=False):
    if not os.path.exists(outpath):
        os.makedirs(outpath)
        
    params = list(obs.keys())
    diffs = np.array([obs[p][:,1:] - obs[ref_val][:,1:] for p in params])
    s_vals = obs[ref_val][:,0]
    multipoles = ['xi0', 'xi2', 'xi4']
    cols = ['c1', 'c2']

    fits_dfs = {}
    print('computing fits for xi0')
    df = pd.DataFrame(columns=cols, index=s_vals)
    if analytic:
        for i in range(len(s_vals)):
            diff = diffs[:, i, 0]
            coefs = np.array([(diff[2]-diff[0])/40., (diff[0]+diff[2]-2*diff[1])/800.])
            df.iloc[i] = coefs
    else:
        for i in range(len(s_vals)):
            diff = diffs[:, i, 0]
            coefs, _ = curve_fit(my_quad_func, params, diff, p0=np.array([1e-7, 1e-9]))
            df.iloc[i] = coefs
    df.to_csv(outpath+outfile+'_xi0.csv', index=True)
    fits_dfs['xi0'] = df

    print('computing fits for xi2')
    df = pd.DataFrame(columns=cols, index=s_vals)
    for i in range(len(s_vals)):
        diff = diffs[:, i, 1]
        coef, _ = curve_fit(my_linear_func, params, diff, p0=np.array([1e-7]))
        df.iloc[i] = [coef[0],0]
    df.to_csv(outpath+outfile+'_xi2.csv', index=True)
    fits_dfs['xi2'] = df
    
    print('computing fits for xi4')
    df = pd.DataFrame(columns=cols, index=s_vals)
    for col in df.columns:
        df[col] = np.zeros(len(df))
    df.to_csv(outpath+outfile+'_xi4.csv', index=True)
    fits_dfs['xi4'] = df
    
    print('finished')
    if return_copy:
        return fits_dfs

def compute_quad_fits_png_obsvec_poles(obs, outfile, outpath, ref_val=0, return_copy=False, analytic=False):
    if not os.path.exists(outpath):
        os.makedirs(outpath)
        
    params = list(obs.keys())
    terms = list(dict.fromkeys(obs[ref_val]['term']))

    multipoles = ['xi0', 'xi2', 'xi4']
    cols = ['c1', 'c2']

    fits_dfs = {}
    print('computing fits for xi0')
    masked = {p:obs[p][obs[p]['term']=='xi0'][['s','obs']] for p in params}
    s_vals = masked[ref_val]['s']
    diffs = np.asarray([np.asarray(masked[p]['obs']) - np.asarray(masked[ref_val]['obs']) for p in params])
    df = pd.DataFrame(columns=cols, index=s_vals)
    for i in range(len(s_vals)):
        diff = diffs[:, i]
        coefs, _ = curve_fit(my_quad_func, params, diff, p0=np.array([1e-7, 1e-9]))
        df.iloc[i] = coefs
    df.index.name = 's'
    df.to_csv(outpath+outfile+'_xi0.csv', index=True)
    fits_dfs['xi0'] = df

    print('computing fits for xi2')
    masked = {p:obs[p][obs[p]['term']=='xi2'][['s','obs']] for p in params}
    s_vals = masked[ref_val]['s']
    diffs = np.asarray([np.asarray(masked[p]['obs']) - np.asarray(masked[ref_val]['obs']) for p in params])
    df = pd.DataFrame(columns=cols, index=s_vals)
    for i in range(len(s_vals)):
        diff = diffs[:, i]
        coef, _ = curve_fit(my_linear_func, params, diff, p0=np.array([1e-7]))
        df.iloc[i] = [coef[0],0]
    df.index.name = 's'
    df.to_csv(outpath+outfile+'_xi2.csv', index=True)
    fits_dfs['xi2'] = df
    
    print('computing fits for xi4')
    masked = {p:obs[p][obs[p]['term']=='xi4'][['s','obs']] for p in params}
    s_vals = masked[ref_val]['s']
    df = pd.DataFrame(columns=cols, index=s_vals)
    for col in df.columns:
        df[col] = np.zeros(len(df))
    df.index.name = 's'
    df.to_csv(outpath+outfile+'_xi4.csv', index=True)
    fits_dfs['xi4'] = df

    to_concat = list(fits_dfs.values())
    to_concat[0]['term'] = 'xi0'
    to_concat[1]['term'] = 'xi2'
    to_concat[2]['term'] = 'xi4'
    full_df = pd.concat(to_concat)
    full_df.index.name = 's'
    full_df.to_csv(outpath+outfile+'.csv', index=True)
    print('finished')
    if return_copy:
        return fits_dfs

def compute_quad_fits_sys(obs, outfile, outpath, ref_val=0, return_copy=False):
    params = list(obs.keys())
    diffs = np.array([obs[p][:,1:] - obs[ref_val][:,1:] for p in params])
    s_vals = obs[ref_val][:,0]
    multipoles = ['xi0', 'xi2', 'xi4']
    cols = ['c1', 'c2']

    quadfits_dfs = {}
    for p_idx in range(len(multipoles)):
        xi = multipoles[p_idx]
        print('computing quadratic fits for '+xi)
        df = pd.DataFrame(columns=cols, index=s_vals)
        for i in range(len(s_vals)):
            diff = diffs[:, i, p_idx]
            
            init = np.array([1e-7, 1e-9])
            coefs, _ = curve_fit(my_quad_func, params, diff, p0=init)

            df.iloc[i] = coefs

        if not os.path.exists(outpath):
            os.makedirs(outpath)
        fname_out = outpath+outfile+'_'+ xi +'.csv'
        df.to_csv(fname_out, index=True)
        quadfits_dfs[xi] = df
    print('finished')

    if return_copy:
        return quadfits_dfs

def compute_quad_fits_obsvec_poles(obs, outfile, outpath, ref_val=0, return_copy=False):
    params = list(obs.keys())
    terms = list(obs[ref_val]['term'])
    diff = np.asarray([np.asarray(obs[p]['obs']) - np.asarray(obs[ref_val]['obs']) for p in params])
    s_vals = list(obs[ref_val]['s'])
    multipoles = ['xi0', 'xi2', 'xi4']
    cols = ['c1', 'c2']

    df = pd.DataFrame(columns=cols, index=s_vals)
    for i in range(len(s_vals)):        
        init = np.array([1e-7, 1e-9])
        coefs, _ = curve_fit(my_quad_func, params, diff[:,i], p0=init)

        df.iloc[i] = coefs
    df['term'] = terms
    if not os.path.exists(outpath):
        os.makedirs(outpath)
    fname_out = outpath+outfile+'.csv'
    df.index.name = 's'
    df.to_csv(fname_out, index=True)
    print('finished')

    if return_copy:
        return df

def compute_legendre_multipoles(DD_pairs, N_gals, boxsize, ell=[0, 2, 4], nmubins=20, mumax=1.0):
    """
    Compute Legendre multipoles from Corrfunc's DDsmu pair counts, using analytical RR estimate.

    Parameters:
    - DD_pairs: structured array from Corrfunc DDsmu (must have smin, smax, npairs, mumax)
    - N_gals: total number of galaxies
    - boxsize: size of the periodic box (same units as smin/smax)
    - ell: list of multipole orders to compute
    - nmubins: number of μ bins used in DDsmu
    - mumax: maximum μ used in DDsmu (typically 1.0)

    Returns:
    - Dictionary mapping ℓ -> (s_bin_centers, xi_ell)
    """
    # μ bin centers and width
    mu_edges = np.linspace(-mumax, mumax, nmubins + 1)
    mu_centers = 0.5 * (mu_edges[:-1] + mu_edges[1:])
    dmu = mu_edges[1] - mu_edges[0]

    # Unique radial bins (smin, smax)
    s_bins = np.array([(row['smin'], row['smax']) for row in DD_pairs])
    s_bins = np.unique(s_bins, axis=0)
    s_bin_centers = 0.5 * (s_bins[:, 0] + s_bins[:, 1])

    # Initialize storage
    multipoles = {L: [] for L in ell}

    volume = boxsize ** 3
    norm_factor = N_gals ** 2 / volume  # analytic RR normalization

    for smin, smax in s_bins:
        s_mask = (DD_pairs['smin'] == smin) & (DD_pairs['smax'] == smax)
        bin_rows = DD_pairs[s_mask]

        if len(bin_rows) != nmubins:
            raise ValueError(f"Expected {nmubins} μ bins, got {len(bin_rows)} for s = ({smin}, {smax})")

        DD = np.array([row['npairs'] for row in bin_rows], dtype=np.float64)

        # Compute expected RR for this shell
        shell_vol = (4.0 / 3.0) * np.pi * (smax**3 - smin**3)
        expected_rr = shell_vol * norm_factor / nmubins  # per μ bin

        # Compute ξ(s, μ)
        xi_mu = DD / expected_rr - 1.0

        for L in ell:
            P_L = legendre(L)(mu_centers)
            xi_L = ((2 * L + 1)/2) * np.sum(xi_mu * P_L) * dmu
            multipoles[L].append(xi_L)

    return {L: (s_bin_centers, np.array(multipoles[L])) for L in ell}

# Function to generate a healpy map representing number density
def generate_num_map(ra, dec, nside):
    npix = hp.nside2npix(nside)

    healpix_indices = hp.ang2pix(nside, ra, dec, lonlat=True)

    norm = hp.nside2pixarea(nside, degrees=True)
    
    # unique_indices is the list of all healpix indices from healpix_indices that are unique,
    # I believe this corresponds to unique RA/DEC bins. 
    unique_healpix_indices = np.unique(healpix_indices)
    
    numbers = []
    # for hpidx in unique_healpix_indices:
    for i in tqdm(range(len(unique_healpix_indices))):
        hpidx = unique_healpix_indices[i]
        
        pixel_indices = np.where(healpix_indices==hpidx)[0]
        N = len(pixel_indices)
        numbers.append(N)

    # fill the fullsky map
    hpx_map = np.full(npix, hp.UNSEEN, dtype=float)
    hpx_map[unique_healpix_indices] = numbers/norm
    return hpx_map

def generate_weight_map(ra, dec, wts, nside=128):
    npix = hp.nside2npix(nside)

    healpix_indices = hp.ang2pix(nside, ra, dec, lonlat=True)
    
    # unique_indices is the list of all healpix indices from healpix_indices that are unique,
    # I believe this corresponds to unique RA/DEC bins. 
    unique_healpix_indices = np.unique(healpix_indices)
    avg_weights = []
    
    # for hpidx in unique_healpix_indices:
    for i in tqdm(range(len(unique_healpix_indices))):
        hpidx = unique_healpix_indices[i]
        
        weight_array_indices = np.where(healpix_indices==hpidx)[0]
        weights = wts[weight_array_indices]
        avg_weight = np.mean(weights)
        avg_weights.append(avg_weight)

    # fill the fullsky map
    hpx_map = np.full(npix, hp.UNSEEN, dtype=float)
    hpx_map[unique_healpix_indices] = avg_weights

    nan_mask = np.isnan(hpx_map)
    hpx_map[nan_mask] = hp.UNSEEN

    return hpx_map

def make_ngc_mask(ra, dec):
    c = SkyCoord(ra*u.deg, dec*u.deg,frame='icrs')
    gc = c.transform_to('galactic')
    sel_ngc = gc.b > 0
    return sel_ngc

def make_des_mask(ra, dec):
    theta, phi = (-dec+90.)*np.pi/180., ra*np.pi/180.
    pix = hp.ang2pix(256,theta,phi,nest=True)
    
    foot = footprint.DR9Footprint(256, mask_lmc=False, clear_south=True, mask_around_des=False, cut_desi=False)
    north, south, des = foot.get_imaging_surveys()

    sel_des = des[pix]
    return sel_des

def Omega_m_z(z: float, Om_m0: float):
    # Case with no curvature!
    Om_L0 = 1-Om_m0
    return Om_m0*(z+1)**3/(Om_m0*(z+1)**3+Om_L0)
 
def calculate_zeff(files):
    if type(files)==str:
        tab = Table.read(files)
    elif type(files)==list:
        tab = vstack([Table.read(file) for file in files])
    zeff = np.average(tab['z'], weights=tab['wts'])
    return zeff

def calc_prior(corrfile, covfile, zeff, cosmo, smax=None):
    fid = Table.read(corrfile)
    if smax == None:
        smax = max(fid['s'])
    mask = ((fid['s'] < 90) | (fid['s']>130)) & (fid['s']<=smax)
    fid_mask = fid[mask]
    
    cov = np.load(covfile)
    cov = cov[:len(mask),:len(mask)]
    cov = cov[mask][:,mask]
    
    s_mask = np.asarray(fid_mask['s'])

    fo = Fourier(cosmo, engine='class')
    pk = fo.pk_interpolator()
    xi = pk.to_xi()

    def func(s, b):
        f = Omega_m_z(zeff,cosmo['Omega_m'])**0.55
        beta = f/b
        return (b**2)*(1 + 2*beta/3 + (beta**2)/5)*xi(s, zeff) 

    popt, pcov = curve_fit(func, s_mask, fid_mask['xi0'], sigma=cov)
    # popt, pcov = curve_fit(func, s_mask, fid_mask['xi0'])
    
    var = np.round(pcov[0]**0.5, 4)
    b1 = np.round(popt[0], 4)
    print(b1, var)
    return b1, var