import numpy as np
import xarray as xr
import metpy

from scipy.optimize import root_scalar

from metpy.units import units

import sys
# sys.path.append("/work/mh1498/m301248/TCO_data/COARE-algorithm/Python/COARE3.5/") 
# import meteo


## what is the reference layer to compute mixed layer AVERAGED quantities?
mixed_avg_levels   = slice(200, 400)

ref_bl_hgt = 500.      # m
ref_bl_density = 1.    # kg / m3

## what height is entrained air from?
entrainment_levels = slice(700, 1000)    # m

## what height does convective downdrafts come from?
downdraft_levels_eu = slice(750, 1000)
downdraft_levels_or = slice(1000, 1500)


Rd = 287.
cp = 1004. # j / kg K
Lv = 2.5e6 # J/kg
g = 9.81   # m/s2



# q_sat related functions
B = 17.502 # 1
C = 240.97 # °C
epsilon = 0.622
    
def e_sat(t):
    # t in K
    e_sat0 = 6.1121 # hPa
    return e_sat0 * np.exp( B*(t-273.15) / (C+(t-273.15) ))

def q_sat(t,p):
    # t in K
    # p in hPa  
    return epsilon*e_sat(t)/(p-e_sat(t))
    
def dq_sat_dt(t,p):
    # t in K
    # p in hPa 
    return epsilon*e_sat(t)*p*B*C/((p-e_sat(t))**2*(C+(t-273.15))**2)

 


def theta_to_T(theta, p):
    """
    input:
    - p (hPa) pressure
    - theta (K) pot temperature
    """
    return theta * (p / 1000.)**(Rd/cp)

def T_to_theta(T, p):
    """
    input:
    - p (hPa) pressure
    - T (K) temperature
    """
    return T * (p / 1000.)**(-Rd/cp)

'''
def rad_terms(sw_in, lw_in, sst):
    return (eps/(1-eps))*lw_in +eps*oc_abs*stefan*(sst)**4 + ((eta/(1-eta)) + eta*(1-oc_alb))*sw_in

def R_net(sw_in, lw_in, sst, theta_bl):
    return rad_terms(sw_in, lw_in, sst) - ((2 - eps)/(1 - eps))*eps*stefan*(theta_bl)**4'''


## compute terms in radiative fluxes, following YK22 
rad_params = {
    "eps": 0.295,
    "oc_abs": 0.97,
    "stefan": 5.67*1e-8,
    "eta": 0.02,
    "oc_alb": 0.055
}
def rad_terms(sw_in, lw_in, sst):
    return (rad_params["eps"]/(1-rad_params["eps"]))*lw_in +rad_params["eps"]*rad_params["oc_abs"]*rad_params["stefan"]*(sst)**4 + ((rad_params["eta"]/(1-rad_params["eta"])) + rad_params["eta"]*(1-rad_params["oc_alb"]))*sw_in

def rad_SB_term(theta_bl):
    return ((2 - rad_params["eps"])/(1 - rad_params["eps"])) * rad_params["eps"] * rad_params["stefan"] * (theta_bl)**4

def compute_RNet(sw_in, lw_in, sst, theta_bl):
    return rad_terms(sw_in, lw_in, sst) - rad_SB_term(theta_bl)

################################################################################################

## TO USE IN SOLVER find_theta_for_pair
## h_{cd} - s_{cd} - Lv*q_sat(s_{cd}/cp) = 0
## where I find theta as cp*\theta = s_cd
def temp_from_h(theta, p, h_cd, Lv, cp, sat_frac):
    # input:
    # - p : pressure in hPa
    # - h_cd : moist static energy at convective downdraft level, J/kg
    # - Lv : latent heat of vaporization = 2.5e6 J/kg
    # - cp : specific heat dry air = 1004.67 J/kg K
    # - sat_frac : fraction of saturation, to test when different from 1.
    T = theta*(p/1000.)**(Rd/cp)
    es = 6.1121 * np.exp(17.502 * ( T -273.15) / (240.97 + ( T -273.15)))     # TRY HERE TO USE theta*(p/1000.)**(R/cp) - returns physically consistent values, but mass fluxes become negative :/
    denominator = p - 0.378 * es * (1.0007 + p * 3.46e-6)
    
    return h_cd/cp - theta - sat_frac*(Lv / cp)*0.622*es*(1.0007 + p * 3.46e-6) / denominator

def find_theta_for_pair(p, h, sat_frac):
    
    f = lambda t : temp_from_h(t, p=p, h_cd=h, Lv=Lv, cp=cp, sat_frac=sat_frac)

    try:
        sol = root_scalar(f, bracket=[270,350], method='brentq')
        return sol.root if sol.converged else np.nan
    except:
        return np.nan
    
# Vectorize the function
vectorized_theta_root = np.vectorize(find_theta_for_pair)


## this function aims at extracting the thermodynamical properties 
## from entrainment heights and downdrafts, from a single profile at a time
def properties_from_profile(profile, mixed_avg_levels, entrainment_levels, downdraft_levels, CD_sat_frac, vert_dim):

    h_cd = (cp*profile["ta"] + Lv*profile["q"] + g*profile[vert_dim]).sel({vert_dim:downdraft_levels})
    p_cd = profile["p"].sel({vert_dim:downdraft_levels}).values/100.  ## hPa
    sfc_p = 1000*np.ones_like(p_cd)

    cd_levels = profile[vert_dim].sel({vert_dim:downdraft_levels}).values

    thetaD = (vectorized_theta_root( sfc_p , h_cd, sat_frac=CD_sat_frac))
    thetaD = xr.DataArray(thetaD, dims=[vert_dim], coords={vert_dim:cd_levels, "p_cd": (vert_dim, p_cd)})
    thetaD = thetaD.rename({vert_dim:"height_cd"})

    qD = CD_sat_frac*(q_sat((thetaD)-273.15 , sfc_p))
    qD = xr.DataArray(qD, dims=[vert_dim], coords={vert_dim:cd_levels, "p_cd": (vert_dim, p_cd)})
    qD = qD.rename({vert_dim:"height_cd"})



    theta_out = profile.theta.sel({vert_dim:entrainment_levels})  #.rename({vert_dim:"height_e"})
    theta_bl  = profile.theta.sel({vert_dim:mixed_avg_levels}).mean(dim = vert_dim) #.rename({vert_dim:"height_e"})

    q_out = profile.q.sel({vert_dim:entrainment_levels})  #.rename({vert_dim:"height_e"})
    q_bl  = profile.q.sel({vert_dim:mixed_avg_levels}).mean(dim = vert_dim) #.rename({vert_dim:"height_e"})


    return xr.Dataset(
        dict(
            thetaD=thetaD,
            qD=qD,
            theta_out=theta_out,
            theta_bl=theta_bl,
            q_out=q_out,
            q_bl=q_bl
        )
        )



## input the properties_from_profile() results
## build the matrix with due coefficients
## to solve for the entrainment and CD mass fluxes
def solve_qTh_equations(profile_props, shf, lhf, RNet, Fa_q, Fa_th):

    # size = (Elevs, 2, 2)
    A = np.zeros((2, 2))
    A[0, 0] = (profile_props["theta_out"].mean() - profile_props["theta_bl"]).values
    A[0, 1] = (profile_props["thetaD"].weighted((profile_props["thetaD"].p_cd).diff(dim="height_cd", n=1)).mean() - profile_props["theta_bl"]).values
    A[1, 0] = (profile_props["q_out"].mean() - profile_props["q_bl"]).values
    A[1, 1] = (profile_props["qD"].weighted((profile_props["thetaD"].p_cd).diff(dim="height_cd", n=1)).mean() - profile_props["q_bl"]).values

    ## DEBUG
    det = np.linalg.det(A)

    # shape (Elevs, 2)
    b = np.zeros((2))
    b[0] = - shf / cp - (RNet) / cp - ref_bl_density*ref_bl_hgt*Fa_th
    b[1] = - lhf / Lv - ref_bl_density*ref_bl_hgt*Fa_q

    # results shape (Elevs, 2)
    x = np.linalg.solve(A, b)

    me = xr.DataArray(x[0], attrs={"units":"kg / m2 s"})
    mD = xr.DataArray(x[1], attrs={"units":"kg / m2 s"})

    m = xr.Dataset(
        dict(
            me = me, 
            mD = mD
        )
    )

    return m, A, det

################################################################################################



def props_and_uncertainties_from_profile(ds, dofs, mixed_levels, entrainment_levels, downdraft_levels, CD_sat_frac, vert_dim, time_dim):
    ds_mean = ds.mean(dim=time_dim)

    mse_mean = (cp*ds_mean["ta"] + Lv*ds_mean["q"] + g*ds_mean[vert_dim]).sel({vert_dim:downdraft_levels})
    mse_std  = (cp*ds["ta"] + Lv*ds["q"] + g*ds[vert_dim]).sel({vert_dim:downdraft_levels}).std(dim=time_dim) / np.sqrt(dofs)  # taking the standard error here
    p_mean = ds_mean["p"].sel({vert_dim:downdraft_levels}).values/100.  ## hPa
    sfc_p = 1000*np.ones_like(p_mean)

    cd_levels = ds_mean[vert_dim].sel({vert_dim:downdraft_levels}).values

    thetaD = (vectorized_theta_root( sfc_p , mse_mean, sat_frac=CD_sat_frac))
    qD = CD_sat_frac*q_sat(thetaD, sfc_p)

    # uncertainty on thetaD to be estimated from the variability of MSE
    # dq*_dTheta \approx dq*_dT
    u_thetaD = (mse_std / ( cp + Lv*dq_sat_dt(thetaD, p_mean) ))
    u_qD     = dq_sat_dt(thetaD, p_mean) * u_thetaD

    thetaD = xr.DataArray(thetaD, dims=[vert_dim], coords={vert_dim:cd_levels, "p_cd": (vert_dim, p_mean)})
    thetaD = thetaD.rename({vert_dim:"height_cd"})
    qD = xr.DataArray(qD, dims=[vert_dim], coords={vert_dim:cd_levels, "p_cd": (vert_dim, p_mean)})
    qD = qD.rename({vert_dim:"height_cd"})

    u_thetaD = xr.DataArray(u_thetaD, dims=[vert_dim], coords={vert_dim:cd_levels, "p_cd": (vert_dim, p_mean)})
    u_thetaD = u_thetaD.rename({vert_dim:"height_cd"})
    u_qD = xr.DataArray(u_qD, dims=[vert_dim], coords={vert_dim:cd_levels, "p_cd": (vert_dim, p_mean)})
    u_qD = u_qD.rename({vert_dim:"height_cd"})


    # same for entrainment
    theta_out = ds_mean.theta.sel({vert_dim:entrainment_levels})  #.rename({vert_dim:"height_e"})
    u_theta_out = ds.theta.sel({vert_dim:entrainment_levels}).std(dim=time_dim) / np.sqrt(dofs)
    theta_bl  = ds_mean.theta.sel({vert_dim:mixed_levels}).mean(dim = vert_dim) #.rename({vert_dim:"height_e"})
    u_theta_bl = ds.theta.sel({vert_dim:mixed_levels}).mean(dim = vert_dim).std(dim=time_dim) / np.sqrt(dofs)

    q_out = ds_mean.q.sel({vert_dim:entrainment_levels})  #.rename({vert_dim:"height_e"})
    u_q_out = ds.q.sel({vert_dim:entrainment_levels}).std(dim=time_dim) / np.sqrt(dofs)
    q_bl  = ds_mean.q.sel({vert_dim:mixed_levels}).mean(dim = vert_dim) #.rename({vert_dim:"height_e"})
    u_q_bl = ds.q.sel({vert_dim:mixed_levels}).mean(dim = vert_dim).std(dim=time_dim) / np.sqrt(dofs)


    return xr.Dataset(
        dict(
            thetaD=thetaD,
            u_thetaD=u_thetaD,
            qD=qD,
            u_qD=u_qD,
            theta_out=theta_out,
            u_theta_out=u_theta_out,
            theta_bl=theta_bl,
            u_theta_bl=u_theta_bl,
            q_out=q_out,
            u_q_out=u_q_out,
            q_bl=q_bl,
            u_q_bl=u_q_bl
        )
        )
