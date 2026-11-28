# =========================================================================== #
"""
Created on Thu Dec 16 10:10:31 2021
@authors: Zachery Brown


Description: This file, summation.py is used to run the final steps of the 
Divide+ConKer algorithm. It requires a directory of grid files, saved by 
running the convolution step. Any ell_max arguments <= than the one used 
in convolution. Each routine sums over and packages the NPCF for a unique N.
"""
# =========================================================================== #

# Retrieve util functions
import src.utils as u

# Required python imports
import time
import json
import os

# numpy required
import numpy as np

# astropy fits required for file reading/writing
from astropy.io import fits
from astropy.table import Table

# ========================= 2PCF SUMMATION STEP ============================= #


def SummationByPartition(data_file: str, rand_file: str, cfg_file: str, ell_max: int,
                  plot_correlation: bool, save_plot: bool, verbose: bool, partition: int, 
                  ftype : str,
                  data_dir = '',  rand_dir = '', use_oqe=False, use_moments=False, data_file2=None, rand_file2=None,
                  zrange=None):
    # A function to sum over grids and compute the Legendre multipoles of 
    #   the 2PCF
    # Requires data and cfg to find the grids, rand to find the divide plen
    # ell_max must be <= ell_max in convolution grid
    # Computes even mltipoles
    # Options to plot and save 2PCF multipoles
    
    # Specify the grid file directory and data name
    datafileString = u.getFileString(data_file, data_file2)
    randfileString = u.getFileString(rand_file, rand_file2)
    tempDir = './grids/'+datafileString+'_'+cfg_file.split('.txt')[0]+'/'
    tempDirRand = './grids/'+randfileString+'_'+cfg_file.split('.txt')[0]+'/'

    # get total number of boxes
    _, _, _, total_boxes, _ = u.getLOSbox(rand_file, cfg_file, 0, rand_file2)
    #total_boxes = 1
    
    # PS to begin routine
    print('\n'+'=================== '+'CONKER 2PCF SUMMATION STEP'+
          ' ===================='+'\n')
    print('Summing over grids for '+datafileString)
            
    if (plot_correlation == False)&(save_plot == True):
        # Immediately trip a failure message if the user wishes to save 
        #   a plot but did not create it by specifying plot_result = True
        print('\n'+'==!==!==!==!==!==!==!==!==!== '+'FAILURE'+
              ' ==!==!==!==!==!==!==!==!==!=='+'\n')
        print('You must run the plotting routine '+
              'to save the correlation plot(s)')
        print('Retry Summation2PCF() with plot_correlation = True')
        print('\n'+'!==!==!==!==!==!==!==!==!==!==!==!=='+
              '!==!==!==!==!==!==!==!==!==!==!'+'\n')
        return
    
    try:
        # Try to read in a kernel grid at ell_max to check that the previous 
        #   step has been completed, Delete if successful
        ktest = np.load(tempDir+'K_0_{}_0_RE.npy'.format(ell_max))
        del ktest
        
    except FileNotFoundError:
        # Trip a failure message if the user wishes to scompute the 2PCF
        #   multipoles up to some ell_max beyond the ones saved in grids
        print('\n'+'==!==!==!==!==!==!==!==!==!== '+'FAILURE'+
              ' ==!==!==!==!==!==!==!==!==!=='+'\n')
        print('ConKer cannot find your convolution files')
        print('This may be for two reasons:')
        print('   1: You DID NOT run the convolution step')
        print('   2: You DID run the convolution step, but '+
              'at a lower ell_max')
        print('Either way, run the convolution step again!')
        print('\n'+'!==!==!==!==!==!==!==!==!==!==!==!=='+
              '!==!==!==!==!==!==!==!==!==!==!'+'\n')
        return

    if use_moments:
        # if you use moments ftype must be npy
        ftype = 'fits'
        # also will need the bin centers and edges for histogramming gamma
        centers = np.load('./params/centers.npy')
        edges = np.load('./params/centers.npy')
    # else:
    # # otherwise try to load files to determine which ftype
    #     try:
    #     # Looks for two test files to get the correct ftype (data and rand)
    #         if use_oqe:
    #             btest = np.load(tempDirRand+'B_0_0_0_RE_w{}_p{}_of_{}.npy'.format(
    #                         ell_max, total_boxes, total_boxes))
    #             btest2 = np.load(tempDir+'W_0_{}_0_RE_p{}_of_{}.npy'.format(
    #                         ell_max, total_boxes, total_boxes))
    #         else:
    #             btest = np.load(tempDirRand+'B_0_0_0_RE_p{}_of_{}.npy'.format(
    #                         total_boxes, total_boxes))
    #             btest2 = np.load(tempDir+'W_0_{}_0_RE_p{}_of_{}.npy'.format(
    #                         ell_max, total_boxes, total_boxes))
            
    #         del btest, btest2
    #         ftype = 'npy'
        
    #     except FileNotFoundError:
    #         # If it wasn't able to find the npy file, set ftype to fits
    #         ftype = 'fits'
        
    # Open the cfg file
    with open('./params/'+cfg_file) as cfgDict:
        cfg_set = json.load(cfgDict)
        
    # Set ell list 
    # Assumes odd multipoles are not computed
    ell_step = list(range(0,ell_max+1,2))
    
    # Read in the data and randoms (for normalization)
    with fits.open('./data/'+ data_dir + data_file) as f:
        data_full1 = f[1].data
        if zrange is not None:
            mask_data_full1 = (data_full1['z']>=zrange[0])&(data_full1['z']<=zrange[1])
            data_full1 = data_full1[mask_data_full1]
    with fits.open('./data/'+ rand_dir + rand_file) as f:
        rand_full1 = f[1].data
        if zrange is not None:
            mask_rand_full1 = (rand_full1['z']>=zrange[0])&(rand_full1['z']<=zrange[1])
            rand_full1 = rand_full1[mask_rand_full1]

    if data_file2 == None:
        data_full2 = data_full1
        rand_full2 = rand_full1
    else:
        with fits.open('./data/' + data_dir + data_file2) as f:
            data_full2 = f[1].data
            if zrange is not None:
                mask_data_full2 = (data_full2['z']>=zrange[0])&(data_full2['z']<=zrange[1])
                data_full2 = data_full2[mask_data_full2]
        with fits.open('./data/'+ rand_dir + rand_file2) as f:
            rand_full2 = f[1].data
            if zrange is not None:
                mask_rand_full2 = (rand_full2['z']>=zrange[0])&(rand_full2['z']<=zrange[1])
                rand_full2 = rand_full2[mask_rand_full2]
        
    # Get the nD and nR normalization values for the full catalogs
    if use_oqe:
        weights = ['wts', 'wtilde', 'w0', 'w2']
    else:
        weights = ['wts']
    nDnR_0 = {}
    nDnR = {}
    for weight in weights:
        nDnR_0[weight] = (np.sum(data_full1[weight]), np.sum(rand_full1[weight]))
        nDnR[weight] = (np.sum(data_full2[weight]), np.sum(rand_full2[weight]))

    if use_oqe:
        wts1_dict = {0:'wtilde', 2:'wtilde', 4:'wts'}
        wts2_dict = {0:'w0', 2:'w2', 4:'wts'}
    else:
        # wts1 = {0:'wts', 2:'wts', 4:'wts'}
        # wts2 = {0:'wts', 2:'wts', 4:'wts'}
        wts1 = 'wts'
        wts2 = 'wts'
    
    # Delete the large fits catalogs
    del data_full1, rand_full1, data_full2, rand_full2
        
    # Initalize the correlation dictionary for data storage
    corr_dict = {}
    
    # Set s and initialize B to 0
    s_values = np.linspace(cfg_set['sMin'],cfg_set['sMax'],cfg_set['sBinN'])
    corr_dict['s'] = s_values
    
    if not use_oqe:
        corr_dict['B'] = np.zeros(len(corr_dict['s']))
    else:
        for ell_idx in range(len(ell_step)):
            corr_dict['Bw'+str(ell_step[ell_idx])] = np.zeros(len(corr_dict['s']))
    # For each ell initialize W_ell
    for ell_idx in range(len(ell_step)):
        corr_dict['W'+str(ell_step[ell_idx])] = np.zeros(len(corr_dict['s']))

    if use_moments:
        # Initalize the moments dictionary for data storage
        moment_dict = {}
        
        # Set s and initialize B to 0
        moment_dict['s'] = s_values
        moment_dict['N'] = np.zeros(len(moment_dict['s']))
        
        
        # For each ell initialize W_ell
        for ell_idx in range(len(ell_step)):
            moment_dict['mu1_'+str(ell_step[ell_idx])] = np.zeros(len(moment_dict['s']))
            moment_dict['mu2_'+str(ell_step[ell_idx])] = np.zeros(len(moment_dict['s']))
            moment_dict['mu3_'+str(ell_step[ell_idx])] = np.zeros(len(moment_dict['s']))
            moment_dict['lin_gamma_sum_'+str(ell_step[ell_idx])] = np.zeros(len(moment_dict['s']))
            moment_dict['quad_gamma_sum_'+str(ell_step[ell_idx])] = np.zeros(len(moment_dict['s']))
            moment_dict['cubic_gamma_sum_'+str(ell_step[ell_idx])] = np.zeros(len(moment_dict['s']))
            
        
    # Initialize timing dict
    with open(tempDir+'timing_info.txt') as timeDic:
        timing = json.load(timeDic)
        
    # Grabs timing info from the divide plan
    timing['T_DIVP'] = fits.open('./divide/plans/'+
                                 randfileString+
                                 '_'+cfg_file.split('.txt')[0]+
                                 '.fits')[1].header['DIV_TIME']
        
    # Initialize file time for summation and file writing
    timing['T_FILESM'] = 0.
    
    # Initialize file time for summation
    timing['T_SUM'] = 0.
    
    # Try creating the necessary directory in case it doesn't exist
    # This will be used by all correlation summation processes
    # Each one attempts to create this dir
    # Thus, no failure message if it already exists
    try:
        os.makedirs('./correlations/'+
                    datafileString+'_'+cfg_file.split('.txt')[0])
    except:
        FileExistsError

    if use_moments:
        try:
            os.makedirs('./moments/'+
                        datafileString+'_'+cfg_file.split('.txt')[0])
        except:
            FileExistsError
        
    for box_idx in range(1):
        # Loop through each partitioned region
    
        if not use_oqe:
            # Start file sum timer
            file_start_time = time.perf_counter()
            
            if ftype == 'npy':
                # If the user saved grids as npy files
            
                # Read in W and B grids
                W_ = np.load(tempDir+'W_p{}_of_{}.npy'.format(
                    partition,total_boxes))
                B_ = ((nDnR_0[wts1][0]/nDnR_0[wts1][1]))*np.load(tempDirRand+'B_p{}_of_{}.npy'.format(
                    partition,total_boxes))
                
            elif ftype == 'fits':
                # If the user saved grids as fits files
                
                # Read in W and B grids
                W_ = u.fits_to_grid_unwrapper(tempDir+'W_p{}_of_{}.fits'.format(
                    partition,total_boxes))
                B_ = u.fits_to_grid_unwrapper(tempDirRand+'B_p{}_of_{}.fits'.format(
                        partition,total_boxes))
                # B_ = ((nDnR_0[wts1][0]/nDnR_0[wts1][1]))*u.fits_to_grid_unwrapper(
                #     tempDirRand+'B_p{}_of_{}.fits'.format(
                #         partition,total_boxes))


            # End file sum timer and update
            file_end_time = time.perf_counter()
            timing['T_FILESM'] += file_end_time - file_start_time
        
        for ell_idx in range(len(ell_step)):
        # Loop through each ell step 
            if use_oqe:
                wts1 = wts1_dict[ell_step[ell_idx]]
                
                # Start file sum timer
                file_start_time = time.perf_counter()
                
                if ftype == 'npy':
                    # If the user saved grids as npy files
                
                    # Read in W and B grids
                    W_ = np.load(tempDir+'W_w{}_p{}_of_{}.npy'.format(
                            ell_step[ell_idx], partition,total_boxes))
                    B_ = ((nDnR_0[wts1][0]/nDnR_0[wts1][1]))*np.load(tempDirRand+'B_w{}_p{}_of_{}.npy'.format(
                            ell_step[ell_idx], partition,total_boxes))
                    
                elif ftype == 'fits':
                    # If the user saved grids as fits files
                    
                    # Read in W and B grids
                    W_ = u.fits_to_grid_unwrapper(tempDir+'W_w{}_p{}_of_{}.fits'.format(
                            ell_step[ell_idx], partition,total_boxes))
                    B_ = ((nDnR_0[wts1][0]/nDnR_0[wts1][1]))*u.fits_to_grid_unwrapper(
                        tempDirRand+'B_w{}_p{}_of_{}.fits'.format(
                            ell_step[ell_idx], partition,total_boxes))
                # End file sum timer and update
                file_end_time = time.perf_counter()
                timing['T_FILESM'] += file_end_time - file_start_time
            
            for s_idx in range(len(corr_dict['s'])):
            # Loop through each s step

                # Start file timer
                file_start_time = time.perf_counter()
                if ftype == 'npy':
                    # If the user saved grids as npy files
                        # Read in the W_1_ell grid
                        W1ell = np.load(
                        tempDir+'W_{}_{}_0_RE_p{}_of_{}.npy'.format(
                            s_idx,ell_step[ell_idx],partition,total_boxes))
                elif ftype == 'fits':
                    # If the user saved grids as fits files
                        # Read in the W_1_ell grid
                        W1ell = u.fits_to_grid_unwrapper(
                        tempDir+'W_{}_{}_0_RE_p{}_of_{}.fits'.format(
                            s_idx,ell_step[ell_idx],partition,total_boxes))
                
                if use_oqe:
                # if using oqe weights
                    wts2 = wts2_dict[ell_step[ell_idx]]
                    
                    if ftype == 'npy':
                    # If the user saved grids as npy files                        
                        # Read in the B_1 convolved grid
                        # Use ell=0 and RE kernel for B
                        B1well = (nDnR[wts2][0]/nDnR[wts2][1])*np.load(
                            tempDirRand+'B_{}_0_0_RE_w{}_p{}_of_{}.npy'.format(
                                s_idx,ell_step[ell_idx],partition,total_boxes))
                    
                    elif ftype == 'fits':
                    # If the user saved grids as fits files                        
                        # Read in the B_1 convolved grid
                        # Use ell=0 and RE kernel for B
                        B1well = (nDnR[wts2][0]/nDnR[wts2][1])*u.fits_to_grid_unwrapper(
                            tempDirRand+'B_{}_0_0_RE_w{}_p{}_of_{}.fits'.format(
                                s_idx,ell_step[ell_idx],partition,total_boxes))
                    if use_moments:
                        eta_rand = B_*B1well
                else:
                # then we are using just fkp weights                        
                    if ftype == 'npy':
                    # If the user saved grids as npy files
                        
                        # Read in the B_1 convolved grid
                        # Use ell=0 and RE kernel for B
                        B1ell = (nDnR[wts2][0]/nDnR[wts2][1])*np.load(
                            tempDirRand+'B_{}_0_0_RE_p{}_of_{}.npy'.format(
                                s_idx,partition,total_boxes))
                    
                    elif ftype == 'fits':
                    # If the user saved grids as fits files
                        
                        # Reaad in the B_1 convolved grid
                        # Use ell=0 and RE kernel for B
                        # B1ell = (nDnR[wts2][0]/nDnR[wts2][1])*u.fits_to_grid_unwrapper(
                        #     tempDirRand+'B_{}_0_0_RE_p{}_of_{}.fits'.format(
                        #         s_idx,partition,total_boxes))
                         B1ell = u.fits_to_grid_unwrapper(tempDirRand+'B_{}_0_0_RE_p{}_of_{}.fits'.format(
                                 s_idx,partition,total_boxes))
                    if use_moments:
                        eta_rand = B_*B1ell

                # End file timer and update
                file_end_time = time.perf_counter()
                timing['T_FILESM'] += file_end_time - file_start_time
                    
                # Start summation timer
                sum_start_time = time.perf_counter()
                # Create a normalization factor 2*ell+1
                # Correct for the scipy ylm normalization when m=0
                norm = (2*ell_step[ell_idx]+1)*(
                    u.ylm_norm_m0(0)/u.ylm_norm_m0(ell_step[ell_idx]))

                # Sum over W_1_ell grids for this kernel size
                corr_dict['W'+
                          str(ell_step[ell_idx])][s_idx] += norm*np.sum(
                              W_*W1ell)
                
                # Sum over B grids for this kernel size
                if use_oqe:
                    corr_dict['Bw'+
                              str(ell_step[ell_idx])][s_idx] += np.sum(B_*B1well)
                else:
                    if ell_idx==0:
                    # if using fkp weights only need ell=0 B counts for 2pcf
                        corr_dict['B'][s_idx] += np.sum(B_*B1ell)
                    # elif use_moments:
                    # # but if using moments still need to save the ell!=0 gammas
                    #     pass
                    else:
                    # if using fkp but not moments move onto next s bin
                        continue

                # if use_moments:
                # # if moments then save the gamma arrays. This will 
                # # likely get updated to save histograms rather than arrays
                #     eta_data = norm*W_*W1ell
                #     res = np.zeros(eta_data.shape, dtype=float)
                #     gamma_s_ell = np.divide(eta_data, eta_rand, out=res, where=eta_rand!=0)
                #     cond = gamma_s_ell != 0
                #     gamma_s_ell_masked = gamma_s_ell[cond]
                #     counts, _ = np.histogram(gamma_s_ell_masked.flatten(), edges)
                #     np.save('./moments/'+datafileString+
                #        '_'+cfg_file.split('.txt')[0]+'/'+'gamma_{}_{}_p{}_of_{}'.format(
                #                         s_idx,ell_step[ell_idx],
                #                         box_idx+1,total_boxes),
                #             counts)

                # End summation timer and update
                sum_end_time = time.perf_counter()
                timing['T_SUM'] += sum_end_time - sum_start_time
                                
        # PS verb to mark the end of a partitioned region
        if verbose:
            print('Finished partition {} of {}'.format(partition,total_boxes))
            
    for ell_idx in range(len(ell_step)):
    # Loop through each ell step
        # Compute the correlation functions
        if use_oqe:
            corr_dict['xi'+str(ell_step[ell_idx])] = corr_dict[
                'W'+str(ell_step[ell_idx])]/corr_dict['Bw'+
                              str(ell_step[ell_idx])]
        else:
            corr_dict['xi'+str(ell_step[ell_idx])] = corr_dict[
                'W'+str(ell_step[ell_idx])]/corr_dict['B']
        if use_moments:
        # actually calculate the moments here:
            for s_idx in range(len(moment_dict['s'])):     
                #counts = []
                # Start file timer
                file_start_time = time.perf_counter()
                t = Table.read('./moments/'+datafileString+ 
                                '_'+cfg_file.split('.txt')[0]+'/'+'gamma_{}_{}.fits'.format(
                                    s_idx, 
                                    ell_step[ell_idx],
                                ))
                N = sum(np.array(t[:]['N']))
                lin_gamma_sum = sum(np.array(t[:]['Linear_Sum']))
                quad_gamma_sum = sum(np.array(t[:]['Quadratic_Sum']))
                cubic_gamma_sum = sum(np.array(t[:]['Cubic_Sum']))

                mu1 = (1/N)*lin_gamma_sum
                mu2 = (1/N)*quad_gamma_sum - mu1**2
                mu3 = (1/N)*cubic_gamma_sum - (3*mu1/N)*quad_gamma_sum + 2*(mu1**3)
                
                
                    # counts.append(np.load('./moments/'+datafileString+
                    #                         '_'+cfg_file.split('.txt')[0]+'/'+
                    #                         'gamma_{}_{}_p{}_of_{}.npy'.format(
                    #                             s_idx,ell_step[ell_idx],
                    #                             box_idx+1,total_boxes)))
                # End file timer and update
                file_end_time = time.perf_counter()
                timing['T_FILESM'] += file_end_time - file_start_time
                
                moment_dict['mu1_'+str(ell_step[ell_idx])][s_idx] = mu1
                moment_dict['mu2_'+str(ell_step[ell_idx])][s_idx] = mu2
                moment_dict['mu3_'+str(ell_step[ell_idx])][s_idx] = mu3
                moment_dict['lin_gamma_sum_'+str(ell_step[ell_idx])][s_idx] = lin_gamma_sum
                moment_dict['quad_gamma_sum_'+str(ell_step[ell_idx])][s_idx] = quad_gamma_sum
                moment_dict['cubic_gamma_sum_'+str(ell_step[ell_idx])][s_idx] = cubic_gamma_sum
                moment_dict['N'][s_idx] = N

                # os.remove('./moments/'+datafileString+ 
                #            '_'+cfg_file.split('.txt')[0]+'/'+'gamma_{}_{}.fits'.format(
                #                s_idx, 
                #                ell_step[ell_idx],
                #            ))
    
    # PS verb for file writing
    if verbose:
        print('Writing 2pcf to file...')
        
    # Create fits column list for the data
    corr_cols=[]
    
    for key in corr_dict.keys():
        # Loop through each column in the corr pkg
        
        # Write the data to a fits column and append
        corr_cols.append(fits.Column(
            name=key,array=corr_dict[key],format='E'))
        
    # Write the correlation data to a fits table
    corr_table = fits.BinTableHDU.from_columns(corr_cols)
    
    # Append the header with timing information
    # Keep file writing/reading time split between convolution and summation
    corr_table.header.set('T_DIVP',timing['T_DIVP'])
    corr_table.header.set('T_MAP',timing['T_MAP'])
    corr_table.header.set('T_CONV',timing['T_CONV'])
    corr_table.header.set('T_KERN',timing['T_KERN'])
    corr_table.header.set('T_FILE',timing['T_FILE'])
    corr_table.header.set('T_FILESM',timing['T_FILESM'])
    corr_table.header.set('T_SUM',timing['T_SUM'])
    
    # Write the corr pkg to file
    # Overwrite is fine here because the routine is fast
    corr_table.writeto('./partition_summations/correlations/'+datafileString+
                       '_'+cfg_file.split('.txt')[0]+'_partition_'+str(partition)+'_corr_pkg_2pcf.fits',
                       overwrite=True)

    if use_moments:
        # PS verb for file writing
        if verbose:
            print('Writing moments to file...')
            
        # Create fits column list for the data
        moment_cols=[]
        
        for key in moment_dict.keys():
            # Loop through each column in the corr pkg
            
            # Write the data to a fits column and append
            moment_cols.append(fits.Column(
                name=key,array=moment_dict[key],format='E'))
            
        # Write the correlation data to a fits table
        moment_table = fits.BinTableHDU.from_columns(moment_cols)
        
        # Append the header with timing information
        # Keep file writing/reading time split between convolution and summation
        moment_table.header.set('T_DIVP',timing['T_DIVP'])
        moment_table.header.set('T_MAP',timing['T_MAP'])
        moment_table.header.set('T_CONV',timing['T_CONV'])
        moment_table.header.set('T_KERN',timing['T_KERN'])
        moment_table.header.set('T_FILE',timing['T_FILE'])
        moment_table.header.set('T_FILESM',timing['T_FILESM'])
        moment_table.header.set('T_SUM',timing['T_SUM'])
        
        # Write the corr pkg to file
        # Overwrite is fine here because the routine is fast
        moment_table.writeto('./partition_summations/moments/'+datafileString+
                       '_'+cfg_file.split('.txt')[0]+'_partition_'+str(partition)+'_2pcf_moments.fits',
                           overwrite=True)
    
    if plot_correlation == False:
        # If the user does not wish to plot results
        
        # PS end and timing breakdown
        print('ConKer 2pcf Summation Step took {} s CPU time'.format(
            timing['T_FILESM']+timing['T_SUM']))
        if verbose:
            print('   Summation time = {} CPU s'.format(timing['T_SUM']))
            print('   File reading time '+
                  '= {} CPU s'.format(timing['T_FILESM']))
        print('\n'+'================================='+
              '=================================='+'\n')
        return
        
    elif plot_correlation == True:
        raise Exception('This option has not been updated and likely is outdated!')
        # If plot is requested
        
        # PS verb to mark plt routine
        if verbose:
            print('Preparing to plot the 2pcf multipoles...')
            
        # Import plt and set params only if needed
        # WARNING -> usetex=True requires a native LATEX distribution!
        import matplotlib.pyplot as plt
        plt.rc('text', usetex=True)
        plt.rc('font', family='serif')
        plt.rc('savefig', bbox = 'tight')
        
        for ell_idx in range(len(ell_step)):
            # For each ell step (even multipoles)
            
            # Create a figure and axes
            fig = plt.figure(figsize=(7, 5))
            ax = fig.add_subplot(111, facecolor ='ghostwhite')
            
            # Plot the 2pcf multipole
            # Error bars are based on "naive" poisson errors from
            #   counts in the B distribution for ell 0
            ax.errorbar(corr_dict['s'],corr_dict['xi{}'.format(
                ell_step[ell_idx])]*corr_dict['s']**2,
                        yerr=(np.sqrt(np.abs(corr_dict['B']))/\
                              corr_dict['B'])*corr_dict['s']**2,
                        xerr=np.ones(len(corr_dict['s']))*\
                            (corr_dict['s'][1]-corr_dict['s'][0])/2,
                        ls='',capsize=3,lw=1,marker='o',
                        ecolor='navy',mec='navy',mfc='skyblue')
                
            # Set the title and axes labels, accounting for all ell
            title = data_file.replace(
                '_', '\_').split('.fits')[0]+r' 2pcf $\ell={}$'.format(
                    ell_step[ell_idx])
            ax.set_title(title)
            ax.set_xlabel(r'$s$ [$h^{-1}$Mpc]')
            ax.xaxis.label.set_fontsize(14)
            ax.set_ylabel(r'$s^2\xi_2^{}$'.format(
                ell_step[ell_idx])+r' [$h^{-2}$Mpc$^{2}$]')
            ax.yaxis.label.set_fontsize(14)
            
            if (save_plot == False)&(ell_step[ell_idx] == ell_step[-1]):
                # If the user does not wish to save the plot
                # Applies to last ell of run
                
                # PS end statement
                print('ConKer 2pcf Summation Step took {} s CPU time'.format(
                    timing['T_SUM']+timing['T_FILESM']))
                
                # PS verb for timing breakdown
                if verbose:
                    print('   Summation time = {} CPU s'.format(
                        timing['T_SUM']))
                    print('   File writing time = {} CPU s'.format(
                        timing['T_FILESM']))
                print('\n'+'==============================='+
                      '===================================='+'\n')
                return
            
            if save_plot == True:
                # If the user will be saving the plot
                
                if ell_idx == 0:
                    # If the first value of ell
                    
                    # PS verb to mark plot saving
                    if verbose:
                        print('Saving plot(s)...')
                        
                # Save each of the figures
                plt.savefig('./correlations/'+data_file.split('.fits')[0]+'_'+
                            cfg_file.split('.txt')[0]+'/plot_2pcf_ell'+
                            str(ell_step[ell_idx])+'.png',dpi=150)
                
                if (ell_step[ell_idx] == ell_step[-1]):
                    # If this is the final ell step
                    
                    # PS end statement
                    print('ConKer 2pcf Summation '+
                          'Step took {} s CPU time'.format(
                              timing['T_SUM']+timing['T_FILESM']))
                    
                    # PS verb for timing breakdown
                    if verbose:
                        print('   Summation time = {} CPU s'.format(
                            timing['T_SUM']))
                        print('   File reading time = {} CPU s'.format(
                            timing['T_FILESM']))
                    print('\n'+'==============================='+
                          '===================================='+'\n')
                    return