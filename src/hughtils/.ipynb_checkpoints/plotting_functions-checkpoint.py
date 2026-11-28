# =========================================================================== #
"""
Authors: Hugh Randall

Description: This file stores many plotting functions helpful in my 2pcf multipoles analysis. 
"""
# =========================================================================== #

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import os
import pandas as pd
import seaborn as sns
import healpy as hp
import src.hughtils.analysis_functions as af 
from astropy.coordinates import SkyCoord

sns.set_theme(palette='muted',font_scale=1.3)
pal = sns.color_palette()

def plot_2pcf_w_diff(obs, ref_param_val, fig_title, param_label, 
                     outfile=None, savefig=False, figdir='./figures/', plot_style='line',
                     leg_font_size=15, s2diff=False, covs=None, return_fig=False):  
    """
    Plots the multipoles of the 2pcf and their response to a given parameter (e.g. f_NL or K_sys).
    The top panel shows the first three even multipoles of the 2pcf for all parameters.
    The bottom shows the residuals with respect to some reference value (often zero).

    Parameters
    ----------
    obs : dict
        Dictionary of 2d numpy arrays. The keys are given by the numerical (non-string) values of the 
        parameters. The values are the 2d numpy arrays containing the 2pcf data table corresponding to the
        given param. The array is assumed to have shape (len(s), 4), where the columns are (s, xi0, xi2, xi4).
    ref_param_val : int or float
        Parameter value against which all 2pcfs will be compared when computing the differences, i.e. the 'null' case.
    fig_title : str
        Title to be given to each plot. Also the name of the output file if savefig is true and outfile is not specified. 
    param_label : str
        Stylistic tex string to be used in the legend to represent the different values of parameters. 
    outfile : str
        The name of the output file of the figure if savefig is true.
    savefig : bool
        Boolean to decide whether the figure is saved. 
    figdir : str
        Directory where the figure will be saved. 
    plot_style : str
        Either 'line' or 'scatter'. 
    leg_font_size : float
        Number defining the fontsize of the legend.
    s2diff : bool
        Boolean deciding if the difference plots include the factor of s^2 or not. Default is true. 
    """
    marker_size = 20
    figsize = (17,7)
    tight = True
    params = list(obs.keys())
    
    fig, axs = plt.subplots(nrows=2, ncols=3, sharex=True, tight_layout=tight, height_ratios=[3, 1], figsize=figsize)

    if covs is not None:
        s2diff = False
        if type(covs)==list:
            if len(covs)==1:
                errors = len(params)*[np.split(np.sqrt(np.diag(covs[0])), 3)]
            else:
                errors = [np.split(np.sqrt(np.diag(cov)), 3) for cov in covs]
        else:
            errors = len(params)*[np.split(np.sqrt(np.diag(covs)), 3)]

    s = obs[ref_param_val][:,0]
    xis_ref = obs[ref_param_val][:, 1:]
    for p in range(len(params)):
        param = params[p]
        xis = obs[param][:, 1:]
        for k in range(axs.shape[1]):
            diff = xis[:,k] - xis_ref[:,k]
            if s2diff:
                diff *= s**2
            if plot_style=='line':
                axs[0,k].plot(s, xis[:,k]*s**2, label=param_label + str(param))
                axs[1,k].plot(s, diff)
                if covs is not None:
                    alpha = 0.3
                    axs[0,k].fill_between(s, (xis[:,k] - errors[p][k])*s**2, (xis[:,k] + errors[p][k])*s**2, alpha=alpha)
                    axs[1,k].fill_between(s, diff - errors[p][k], diff + errors[p][k], alpha=alpha)
            elif plot_style=='scatter':
                axs[0,k].scatter(s, xis[:,k]*s**2, s=marker_size, label=param_label + str(param))
                axs[1,k].scatter(s, diff, s=marker_size)
            
    
    titles = ['Monopole', 'Quadrupole', 'Hexadecapole']
    ells = [0,2,4]
    for k in range(axs.shape[1]):
        axs[0,k].set(ylabel=rf'$s^2\xi_2^{0 + 2*k}$',
                      title=titles[k]+f' ({fig_title})')
        axs[0,k].legend(fontsize=leg_font_size)
        if s2diff:
            axs[1,k].set(xlabel=r'$s ~h^{-1}$Mpc',
                          ylabel=rf'$s^2\Delta\xi_2^{0 + 2*k}$')
        else:
            axs[1,k].set(xlabel=r'$s ~h^{-1}$Mpc',
                          ylabel=rf'$\Delta\xi_2^{0 + 2*k}$')
    if savefig:
        if outfile == None:
            outfile = fig_title
        outfile = outfile.replace(' ', '_') 
        outfile += '_'
        outfile = outfile + f'2pcf_w_diff'
        fname_out = figdir+outfile+'.jpg'
        print(fname_out)
        dir_exists = os.path.isdir(figdir)
        if dir_exists:
            fig.savefig(fname_out, dpi=300)
        else:
            os.makedirs(figdir)
            fig.savefig(fname_out, dpi=300)
    plt.show(fig)
    
    if return_fig:
        return fig, axs

def plot_2pcf_no_diff(obs, ref_param_val, fig_title, param_label, 
                     outfile=None, savefig=False, figdir='./figures/', plot_style='line',
                     leg_font_size=15, s2diff=False, covs=None, return_fig=False):  
    """
    Plots the multipoles of the 2pcf and their response to a given parameter (e.g. f_NL or K_sys).
    The top panel shows the first three even multipoles of the 2pcf for all parameters.
    The bottom shows the residuals with respect to some reference value (often zero).

    Parameters
    ----------
    obs : dict
        Dictionary of 2d numpy arrays. The keys are given by the numerical (non-string) values of the 
        parameters. The values are the 2d numpy arrays containing the 2pcf data table corresponding to the
        given param. The array is assumed to have shape (len(s), 4), where the columns are (s, xi0, xi2, xi4).
    ref_param_val : int or float
        Parameter value against which all 2pcfs will be compared when computing the differences, i.e. the 'null' case.
    fig_title : str
        Title to be given to each plot. Also the name of the output file if savefig is true and outfile is not specified. 
    param_label : str
        Stylistic tex string to be used in the legend to represent the different values of parameters. 
    outfile : str
        The name of the output file of the figure if savefig is true.
    savefig : bool
        Boolean to decide whether the figure is saved. 
    figdir : str
        Directory where the figure will be saved. 
    plot_style : str
        Either 'line' or 'scatter'. 
    leg_font_size : float
        Number defining the fontsize of the legend.
    s2diff : bool
        Boolean deciding if the difference plots include the factor of s^2 or not. Default is true. 
    """
    marker_size = 20
    figsize = (17,5.5)
    tight = True
    params = list(obs.keys())
    
    fig, axs = plt.subplots(ncols=3, sharex=True, tight_layout=tight, figsize=figsize)

    if covs is not None:
        s2diff = False
        if type(covs)==list:
            if len(covs)==1:
                errors = len(params)*[np.split(np.sqrt(np.diag(covs[0])), 3)]
            else:
                errors = [np.split(np.sqrt(np.diag(cov)), 3) for cov in covs]
        else:
            errors = len(params)*[np.split(np.sqrt(np.diag(covs)), 3)]

    s = obs[ref_param_val][:,0]
    xis_ref = obs[ref_param_val][:, 1:]
    for p in range(len(params)):
        param = params[p]
        xis = obs[param][:, 1:]
        for k in range(len(axs)):
            if plot_style=='line':
                axs[k].plot(s, xis[:,k]*s**2, label=param_label + str(param))
                if covs is not None:
                    alpha = 0.3
                    axs[k].fill_between(s, (xis[:,k] - errors[p][k])*s**2, (xis[:,k] + errors[p][k])*s**2, alpha=alpha)
            elif plot_style=='scatter':
                axs[k].scatter(s, xis[:,k]*s**2, s=marker_size, label=param_label + str(param))            
    
    titles = ['Monopole', 'Quadrupole', 'Hexadecapole']
    ells = [0,2,4]
    for k in range(len(axs)):
        axs[k].set(xlabel=r'$s ~h^{-1}$Mpc',
                     ylabel=rf'$s^2\xi_2^{0 + 2*k}$',
                      title=titles[k]+f' ({fig_title})')
        axs[k].legend(fontsize=leg_font_size)
        
    if savefig:
        if outfile == None:
            outfile = fig_title
        outfile = outfile.replace(' ', '_') 
        outfile += '_'
        outfile = outfile + f'2pcf_w_diff'
        fname_out = figdir+outfile+'.jpg'
        print(fname_out)
        dir_exists = os.path.isdir(figdir)
        if dir_exists:
            fig.savefig(fname_out, dpi=300)
        else:
            os.makedirs(figdir)
            fig.savefig(fname_out, dpi=300)
    plt.show(fig)
    
    if return_fig:
        return fig, axs

def plot_2pcf_w_diff_obsvec_poles(obs, ref_param_val, fig_title, param_label, 
                     outfile=None, savefig=False, figdir='./figures/', plot_style='line',
                     leg_font_size=15, s2diff=False, covs=None, return_fig=False):  
    """
    Plots the multipoles of the 2pcf and their response to a given parameter (e.g. f_NL or K_sys).
    The top panel shows the first three even multipoles of the 2pcf for all parameters.
    The bottom shows the residuals with respect to some reference value (often zero).

    Parameters
    ----------
    obs : dict
        Dictionary of 2d numpy arrays. The keys are given by the numerical (non-string) values of the 
        parameters. The values are the 2d numpy arrays containing the 2pcf data table corresponding to the
        given param. The array is assumed to have shape (len(s), 4), where the columns are (s, xi0, xi2, xi4).
    ref_param_val : int or float
        Parameter value against which all 2pcfs will be compared when computing the differences, i.e. the 'null' case.
    fig_title : str
        Title to be given to each plot. Also the name of the output file if savefig is true and outfile is not specified. 
    param_label : str
        Stylistic tex string to be used in the legend to represent the different values of parameters. 
    outfile : str
        The name of the output file of the figure if savefig is true.
    savefig : bool
        Boolean to decide whether the figure is saved. 
    figdir : str
        Directory where the figure will be saved. 
    plot_style : str
        Either 'line' or 'scatter'. 
    leg_font_size : float
        Number defining the fontsize of the legend.
    s2diff : bool
        Boolean deciding if the difference plots include the factor of s^2 or not. Default is true. 
    """
    marker_size = 20
    figsize = (17,7)
    tight = True
    params = list(obs.keys())
    
    fig, axs = plt.subplots(nrows=2, ncols=3, sharex=True, tight_layout=tight, height_ratios=[3, 1], figsize=figsize)

    if covs is not None:
        raise Exception('This option needs to be modified!')
        s2diff = False
        if type(covs)==list:
            if len(covs)==1:
                errors = len(params)*[np.split(np.sqrt(np.diag(covs[0])), 3)]
            else:
                errors = [np.split(np.sqrt(np.diag(cov)), 3) for cov in covs]
        else:
            errors = len(params)*[np.split(np.sqrt(np.diag(covs)), 3)]

    ref = obs[ref_param_val]
    terms = list(dict.fromkeys(ref['term']))
    refs = [ref[ref['term']==term] for term in terms]

    for p in range(len(params)):
        param = params[p]
        temp = obs[param]
        temps = [temp[temp['term']==term] for term in terms]
        for k in range(axs.shape[1]):
            s = refs[k]['s']
            diff = temps[k]['obs'] - refs[k]['obs']
            if s2diff:
                diff *= s**2
            axs[0,k].plot(s, temps[k]['obs']*s**2, label=param_label + str(param))
            axs[1,k].plot(s, diff)
            if covs is not None:
                raise Exception('No! How did you even make it this far?!?')
                # alpha = 0.3
                # axs[0,k].fill_between(s, (xis[:,k] - errors[p][k])*s**2, (xis[:,k] + errors[p][k])*s**2, alpha=alpha)
                # axs[1,k].fill_between(s, diff - errors[p][k], diff + errors[p][k], alpha=alpha)

    titles = ['Monopole', 'Quadrupole', 'Hexadecapole']
    ells = [0,2,4]
    for k in range(axs.shape[1]):
        axs[0,k].set(ylabel=rf'$s^2\xi_2^{0 + 2*k}$',
                      title=titles[k]+f' ({fig_title})')
        axs[0,k].legend(fontsize=leg_font_size)
        if s2diff:
            axs[1,k].set(xlabel=r'$s ~h^{-1}$Mpc',
                          ylabel=rf'$s^2\Delta\xi_2^{0 + 2*k}$')
        else:
            axs[1,k].set(xlabel=r'$s ~h^{-1}$Mpc',
                          ylabel=rf'$\Delta\xi_2^{0 + 2*k}$')
    if savefig:
        if outfile == None:
            outfile = fig_title
        outfile = outfile.replace(' ', '_') 
        outfile += '_'
        outfile = outfile + f'2pcf_w_diff'
        fname_out = figdir+outfile+'.jpg'
        print(fname_out)
        dir_exists = os.path.isdir(figdir)
        if dir_exists:
            fig.savefig(fname_out, dpi=300)
        else:
            os.makedirs(figdir)
            fig.savefig(fname_out, dpi=300)
    plt.show(fig)
    
    if return_fig:
        return fig, axs

def plot_quad_fits(obs, fits_dict, param_label, ref_param_val=0, concise=False, outfile=None, savefig=False, figdir='./figures/'):
    """
    Creates figures showing 3x3 plots multipoles of the 2pcf and their quadratic dependence 
    on a given parameter (e.g. f_NL or K_sys). It plots the data the fit is made from as well as the (pre-existing) 
    best fit line. The rows of the figure correspond to different scales and the columns of the figure corresponds
    to the term of the 2pcf (xi0, xi2, or xi4). By default, all scales are plotted and however many figures are needed 
    to cover the full range of scales will be plotted. Optionally, you can create a 'concise' version that only plots
    three scales: one low, one medium, and one high w.r.t. the given range of scales. 

    Parameters
    ----------
    obs : dict
        Dictionary of 2d numpy arrays. The keys are given by the numerical (non-string) values of the 
        parameters. The values are the 2d numpy arrays containing the 2pcf data table corresponding to the
        given param. The array is assumed to have shape (len(s), 4), where the columns are (s, xi0, xi2, xi4).
    fits_dict : dict
        Dictionary of pandas dataframes. The keys are ['xi0', 'xi2', 'xi4'], and the corresponding values are 
        dataframes storing the quadratic fit coefficients. The dataframes are indexed by the scale (s), and the columns
        are ['c1','c2'] corresponding to the linear and quadratic coefficients, respectively.
    param_label : str
        Stylistic tex string to be used in the legend to represent the different values of parameters. 
    ref_param_val : int or float
        Parameter value against which all 2pcfs will be compared when computing the differences, i.e. the 'null' case.
    concise : bool
        Boolean deciding whether all scales will be plotted or only a summarizing subset.
    outfile : str
        The name of the output file of the figure if savefig is true.
    savefig : bool
        Boolean to decide whether the figure is saved. 
    figdir : str
        Directory where the figure will be saved. 
    """
    # Define important values to be used later
    params = list(obs.keys())
    diffs = np.array([obs[p][:,1:] - obs[ref_param_val][:,1:] for p in params])
    num_s_values = obs[ref_param_val].shape[0]
    multipoles = ['xi0', 'xi2', 'xi4']
    s_vals = obs[ref_param_val][:,0]
    ells = [0,2,4]
    titles = ['Monopole', 'Quadrupole', 'Hexadecapole']

    # Define plot features 
    marker_size = 20
    figsize = (16,10)
    tight = True

    # Define model x with wiggle room so the plot doesn't look cramped
    xmin, xmax = min(params), max(params)
    buffer = 0.15*xmax
    x = np.linspace(xmin-buffer, xmax+buffer, 1000)    

    if concise:
        first_idxs = [0]
        sbins_dict = {k: s_vals[k::12] for k in first_idxs}
        diff_row_idxs = {k: k+(12*np.array([0,1,2])) for k in first_idxs}
    else: 
        first_idxs = list(range(0, num_s_values, 3))   
        sbins_dict = {k: s_vals[k:k+3] for k in first_idxs}
        diff_row_idxs = {k: k+np.array([0,1,2]) for k in first_idxs}

    for k, sbins in sbins_dict.items():
        fig, axs = plt.subplots(nrows=3, ncols=3, sharex=True, tight_layout=tight, figsize=figsize)
        for row in range(axs.shape[0]):
            diff_row = diff_row_idxs[k][row]
            for col in range(axs.shape[0]):
                try:
                    s = s_vals[diff_row]
                    xi = multipoles[col]
                    
                    diff = diffs[:,diff_row,col]
                    c1, c2 = fits_dict[xi].loc[s]['c1'], fits_dict[xi].loc[s]['c2']
                    fit = c1*x+c2*x**2
    
                    axs[row,col].scatter(params, diff, s=marker_size)
                    axs[row,col].plot(x, fit)
                    axs[row,col].set(ylabel=rf'$\Delta\xi_2^{ells[col]}(s={sbins[row]})$')
                except IndexError:
                    continue
        for i in range(axs.shape[0]):
            axs[0,i].set(title=titles[i]+' Difference')
            axs[2,i].set(xlabel=param_label)
        if savefig:
            if outfile==None:
                raise Exception('Figure will be saved but outfile was not specified!')
            outfile = outfile.replace(' ', '_')
            if concise:
                outfile_temp = outfile + '_concise'
            else:
                outfile_temp = outfile + f'_p{k//3}'
            if not os.path.exists(figdir):
                os.mkdir(figdir)
                
            fname_out = figdir+outfile_temp+'.jpg'
            print(fname_out)
            fig.savefig(fname_out, dpi=300)
        plt.show(fig)

# def plot_quad_fits_obsvec_poles(obs, fits_dict, param_label, 
#                                 ref_param_val=0, concise=False, 
#                                 outfile=None, savefig=False, figdir='./figures/'):
#     """
#     Creates figures showing 3x3 plots multipoles of the 2pcf and their quadratic dependence 
#     on a given parameter (e.g. f_NL or K_sys). It plots the data the fit is made from as well as the (pre-existing) 
#     best fit line. The rows of the figure correspond to different scales and the columns of the figure corresponds
#     to the term of the 2pcf (xi0, xi2, or xi4). By default, all scales are plotted and however many figures are needed 
#     to cover the full range of scales will be plotted. Optionally, you can create a 'concise' version that only plots
#     three scales: one low, one medium, and one high w.r.t. the given range of scales. 

#     Parameters
#     ----------
#     obs : dict
#         Dictionary of 2d numpy arrays. The keys are given by the numerical (non-string) values of the 
#         parameters. The values are the 2d numpy arrays containing the 2pcf data table corresponding to the
#         given param. The array is assumed to have shape (len(s), 4), where the columns are (s, xi0, xi2, xi4).
#     fits_dict : dict
#         Dictionary of pandas dataframes. The keys are ['xi0', 'xi2', 'xi4'], and the corresponding values are 
#         dataframes storing the quadratic fit coefficients. The dataframes are indexed by the scale (s), and the columns
#         are ['c1','c2'] corresponding to the linear and quadratic coefficients, respectively.
#     param_label : str
#         Stylistic tex string to be used in the legend to represent the different values of parameters. 
#     ref_param_val : int or float
#         Parameter value against which all 2pcfs will be compared when computing the differences, i.e. the 'null' case.
#     concise : bool
#         Boolean deciding whether all scales will be plotted or only a summarizing subset.
#     outfile : str
#         The name of the output file of the figure if savefig is true.
#     savefig : bool
#         Boolean to decide whether the figure is saved. 
#     figdir : str
#         Directory where the figure will be saved. 
#     """
#     # Define important values to be used later
#     params = list(obs.keys())
#     diffs = np.array([obs[p][:,1:] - obs[ref_param_val][:,1:] for p in params])
#     num_s_values = obs[ref_param_val].shape[0]
#     multipoles = ['xi0', 'xi2', 'xi4']
#     s_vals = obs[ref_param_val][:,0]
#     ells = [0,2,4]
#     titles = ['Monopole', 'Quadrupole', 'Hexadecapole']

#     # Define plot features 
#     marker_size = 20
#     figsize = (16,10)
#     tight = True

#     # Define model x with wiggle room so the plot doesn't look cramped
#     xmin, xmax = min(params), max(params)
#     buffer = 0.15*xmax
#     x = np.linspace(xmin-buffer, xmax+buffer, 1000)    

#     if concise:
#         first_idxs = [0]
#         sbins_dict = {k: s_vals[k::12] for k in first_idxs}
#         diff_row_idxs = {k: k+(12*np.array([0,1,2])) for k in first_idxs}
#     else: 
#         first_idxs = list(range(0, num_s_values, 3))   
#         sbins_dict = {k: s_vals[k:k+3] for k in first_idxs}
#         diff_row_idxs = {k: k+np.array([0,1,2]) for k in first_idxs}

#     for k, sbins in sbins_dict.items():
#         fig, axs = plt.subplots(nrows=3, ncols=3, sharex=True, tight_layout=tight, figsize=figsize)
#         for row in range(axs.shape[0]):
#             diff_row = diff_row_idxs[k][row]
#             for col in range(axs.shape[0]):
#                 try:
#                     s = s_vals[diff_row]
#                     xi = multipoles[col]
                    
#                     diff = diffs[:,diff_row,col]
#                     c1, c2 = fits_dict[xi].loc[s]['c1'], fits_dict[xi].loc[s]['c2']
#                     fit = c1*x+c2*x**2
    
#                     axs[row,col].scatter(params, diff, s=marker_size)
#                     axs[row,col].plot(x, fit)
#                     axs[row,col].set(ylabel=rf'$\Delta\xi_2^{ells[col]}(s={sbins[row]})$')
#                 except IndexError:
#                     continue
#         for i in range(axs.shape[0]):
#             axs[0,i].set(title=titles[i]+' Difference')
#             axs[2,i].set(xlabel=param_label)
#         if savefig:
#             if outfile==None:
#                 raise Exception('Figure will be saved but outfile was not specified!')
#             outfile = outfile.replace(' ', '_')
#             if concise:
#                 outfile_temp = outfile + '_concise'
#             else:
#                 outfile_temp = outfile + f'_p{k//3}'
#             if not os.path.exists(figdir):
#                 os.mkdir(figdir)
                
#             fname_out = figdir+outfile_temp+'.jpg'
#             print(fname_out)
#             fig.savefig(fname_out, dpi=300)
#         plt.show(fig)

def plot_correlation_matrix(corr, figtitle, savefig=False, fname_out=None, figdir='./figures/'):
    sns.set_style("white")
    plt.imshow(corr, origin='lower')
    plt.colorbar(label=r'$C_{ij}/\sqrt{C_{ii}C_{jj}}$')
    plt.suptitle(r'Correlation matrix - {}'.format(figtitle), fontsize=15)
    plt.tick_params(which='both', bottom=False, left=False, labelbottom=False, labelleft=False)
    plt.xlabel(r'bin-$i$')
    plt.ylabel(r'bin-$j$')
    if savefig:
        if fname_out == None:
            print('If savefig=True an output filename must be specified!')
            return
        plt.savefig(figdir+fname_out+'.jpg')
    plt.show()
    sns.set_theme(palette='muted',font_scale=1.3)      

def plot_moll(healpix_map, title, cbar_label, 
              cmap='plasma', bounds=(None,None), savefig=False, filename=None, figdir='./figures/'):
    """
    Plots a 2D angular map using healpy along with a colorbar corresponding to whatever parameter
    you are displaying (number density, WEIGHT_SYS distribution, etc.). 

    Parameters
    ----------
    healpix_map : numpy array
        One dimensional numpy array containing the healpix data. 
    title : str
        Title to be given to the plot.
    cbar_label : str
        Label for the colorbar. 
    cmap : str
        Colormap displayed by the colorbar.
    bounds : tuple
        A 2-tuple defining the minimum and maximum value displayed by the colorbar. The minimum is
        given by 'bounds[0]', and the maximum by 'bounds[1]'. If you only wish to set a lower/upper bound,
        you must set the other value to 'None'. By default, the bounds are the min/max of 'healpix_map'.
    savefig : bool
        Boolean to decide whether the figure is saved. 
    filename : str
        Full output filename of the figure if it is saved. Defaults to the title name.
    figdir : str
        Directory where the figure will be saved. 
    """
    if filename==None:
        filename = title.replace(' ', '_') + '.jpg'
    
    #define a figure and size
    fig = plt.figure(figsize=(10,7)) 
    
    #find minimum and maximum to normalise the colorbar
    remove_idx = np.where(healpix_map==hp.UNSEEN)
    temp = np.delete(healpix_map, remove_idx)

    mmin, mmax = bounds[0], bounds[1]
    if mmin==None:
        mmin = min(temp)
    if mmax==None:
        mmax = max(temp)
    
    #create a mollview projection from healpy and add custom colorbar and colormap
    rot = (120, 0, 0)
    hp.mollview((healpix_map), hold=True, nest=False,cmap=cmap,min=mmin,max=mmax,notext=True,fig=1,
                title=title, 
                cbar=False, 
                rot=rot,
                badcolor='white')
    
    l = np.linspace(0, 360, 1000)
    b = np.zeros(len(l))
    eq = SkyCoord(l, b, frame='galactic', unit='deg')
    ra, dec = eq.icrs.ra.value, eq.icrs.dec.value
    galactic_plane, = hp.projplot(ra, dec, lonlat=True, color='k', label='galactic plane')
    
    #add meridians and parallels
    hp.graticule(dpar=15, dmer=30)
    
    #create a colorbar axis
    cax = fig.add_axes([0.125, 0.12, 0.775, 0.03])
    #create a colorbar and normalise it
    cb = mpl.colorbar.ColorbarBase(cax,cmap=cmap,norm=mpl.colors.Normalize(vmin=mmin,vmax=mmax),
                                   orientation='horizontal')
    
    #add label to colorbar
    cb.set_label(cbar_label,fontsize=10)
    cb.solids.set_edgecolor("face")
    plt.legend(handles=[galactic_plane], loc='best', bbox_to_anchor=(0.5, 3.5, 0.5, 0.5))

    if savefig:
        dir_exists = os.path.isdir(figdir)
        if dir_exists:
            plt.savefig(figdir+filename, dpi=300)
        else:
            os.makedirs(figdir)
            plt.savefig(figdir+filename, dpi=300)
    plt.show()

def make_angular_plot(ra, dec, nside=64, title='Number density sky plot', cbar_label='number density'):
    hpmap = af.generate_num_map(ra, dec, nside)
    plot_moll(hpmap, title=title, cbar_label=cbar_label)