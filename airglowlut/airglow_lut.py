import os
import argparse
import numpy as np
import pandas as pd
import dask
from dask.diagnostics import ProgressBar
from netCDF4 import Dataset
from pathlib import Path
from typing import Union, Tuple
from scipy.optimize import curve_fit
from scipy.interpolate import griddata
from scipy.stats import pearsonr
from datetime import datetime
import ephem
import warnings
from time import sleep

FIXED_HEIGHTS = np.array([10, 15, 25, 30, 35, 40, 45, 55, 60, 65, 75, 85, 270])

FINE_HEIGHTS = np.linspace(0, 100, 340)  # ~0.295 km resolution from 0 to 100 km

FIXED_LATDIF = np.arange(-75, 81, 5)  # 32 bins


@dask.delayed
def get_info(
    file_path: str, mask_downward: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Read from the input data files

    Inputs:
        - file_path (str): full path to the input data file

    Outputs:
        Dictionary containing:
        - subsolar_latitude (np.ndarray): array of subsolar latitudes (degrees)
        - latitude (np.ndarray): array of latitudes (degrees)
        - solar_zenith_angle (np.ndarray): array of solar zenith angles (degrees)
        - tangent_height (np.ndarray): array of tangent heights (km)
        - excited_o2 (np.ndarray): array of O2 in the singlet delta state (molec/cm3)
    """
    while True:
        # there are some issues when opening many netCDF files in parallel with dask tasks
        # while the same code block works well on its own
        # use this loop to retry opening the file a few times when it encouters a problem
        ntries = 0
        try:
            with Dataset(file_path, "r") as nc:
                time = nc["time"][:].filled(np.nan)
                excited_o2 = nc["singlet_delta/excited_O2"][:].filled(np.nan)
                excited_o2_dofs = nc["singlet_delta/excited_O2_dofs"][:].filled(np.nan)
                sza = nc["solar_zenith_angle"][:].filled(np.nan)
                lat = nc["latitude"][:].filled(np.nan)
                tangent_height = nc["tangent_height"][:].filled(np.nan)
                if_success = nc["singlet_delta/if_success"][:].filled(0).astype(bool)
                nacross = nc.dimensions["across_track"].size
                nvertical = nc.dimensions["vertical"].size
        except Exception as e:
            ntries += 1
            sleep(0.1)
            if ntries > 50:
                raise e
        else:
            break

    # Compute subsolar point latitude
    timestamp = pd.Timestamp(2000, 1, 1) + pd.Timedelta(seconds=1) * time[:, 0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        ssp_lat = np.rad2deg([ssp(pd.Timestamp(i).to_pydatetime())[0] for i in timestamp])
    ssp_lat = np.repeat(ssp_lat[:, np.newaxis], nacross, axis=1)
    ssp_lat = np.repeat(ssp_lat[:, :, np.newaxis], nvertical, axis=2)

    # make sure the arrays have homogenous dimensions so we can concatenate them between files, pad with NaNs
    while sza.shape[1] < 9:
        if_success = np.insert(if_success, -1, np.nan, axis=1)
        ssp_lat = np.insert(ssp_lat, -1, np.nan, axis=1)
        sza = np.insert(sza, -1, np.nan, axis=1)
        lat = np.insert(lat, -1, np.nan, axis=1)
        excited_o2 = np.insert(excited_o2, -1, np.nan, axis=1)
        excited_o2_dofs = np.insert(excited_o2_dofs, -1, np.nan, axis=1)
        tangent_height = np.insert(tangent_height, -1, np.nan, axis=1)

    while sza.shape[-1] < 16:
        ssp_lat = np.insert(ssp_lat, -1, np.nan, axis=2)
        sza = np.insert(sza, -1, np.nan, axis=2)
        lat = np.insert(lat, -1, np.nan, axis=2)
        excited_o2 = np.insert(excited_o2, -1, np.nan, axis=2)
        excited_o2_dofs = np.insert(excited_o2_dofs, -1, np.nan, axis=2)
        tangent_height = np.insert(tangent_height, -1, np.nan, axis=2)

    # Some sanity filters
    excited_o2[excited_o2_dofs < 0.9] = np.nan

    lat[np.abs(lat) > 90] = np.nan
    sza[np.abs(sza) > 200] = np.nan
    tangent_height[tangent_height < 0] = np.nan

    if mask_downward:
        maxline = np.nanargmax(lat[:, 3, 7])
        minline = np.nanargmin(lat[:, 3, 7])
        if_success[0:maxline] = False
        if_success[minline:] = False

    lat = lat[if_success]
    sza = sza[if_success]
    tangent_height = tangent_height[if_success]
    excited_o2 = excited_o2[if_success]
    ssp_lat = ssp_lat[if_success]

    return {
        "subsolar_latitude": ssp_lat,
        "latitude": lat,
        "solar_zenith_angle": sza,
        "tangent_height": tangent_height,
        "excited_o2": excited_o2,
    }


def gaussian(x: Union[float, np.ndarray], a: float, b: float, c: float) -> Union[float, np.ndarray]:
    return a * np.exp(-((x - b) ** 2) / (2 * c**2))


def quadratic(
    x: Union[float, np.ndarray], a: float, b: float, c: float
) -> Union[float, np.ndarray]:
    return a * x**2 + b * x + c


def ssp(date: datetime):
    """
    Get the latitude and longitude of the sub-solar point

    Inputs:
        - date : UTC datetime object
    Outputs:
        - lat : sub-solar point latitude (radians)
        - lon : sub-solar point longitude (radians)
    """
    if pd.isnull(date):
        return np.nan, np.nan

    greenwitch = ephem.Observer()
    greenwitch.lon = "0"
    greenwitch.lat = "0"
    greenwitch.date = date
    greenwitch.pressure = 0

    sun = ephem.Sun(greenwitch)

    sun.compute(greenwitch.date)

    lon = sun.ra - greenwitch.sidereal_time()

    if lon < -180:
        lon = lon + 360
    if lon > 180:
        lon = lon - 360

    lat = sun.dec

    return lat, lon


def derive_lut(
    x_in: np.ndarray,
    tangent_height_in: np.ndarray,
    excited_o2_in: np.ndarray,
    fixed_x: np.ndarray,
    fixed_y: np.ndarray,
    fixed_y_fine: np.ndarray,
):
    x_grid, height_grid = np.meshgrid(fixed_x, fixed_y)

    print(f"Compute raw LUT from {excited_o2_in.size} entries")
    excited_o2_lut = griddata((x_in, tangent_height_in), excited_o2_in, (x_grid, height_grid))

    print("Compute gaussian fits LUT")
    nx = fixed_x.size
    excited_o2_gauss_fit_lut = np.zeros((fixed_y_fine.size, nx)) * np.nan
    peak_height = np.zeros(nx) * np.nan
    peak_width = np.zeros(nx) * np.nan
    peak_amp = np.zeros(nx) * np.nan
    for i, x in enumerate(fixed_x):
        y = np.nan_to_num(excited_o2_lut[:, i], nan=0)  # set nans to 0
        # initial guesses are peak [amplitude,height,width]
        popt, _ = curve_fit(gaussian, fixed_y, y, p0=[8e10, 50, 10])
        gauss_fit = gaussian(fixed_y, *popt)
        r_squared = pearsonr(gauss_fit, y)[0] ** 2
        if r_squared > 0.9:
            peak_amp[i] = popt[0]
            peak_height[i] = popt[1]
            peak_width[i] = popt[2]

            excited_o2_gauss_fit_lut[:, i] = gaussian(fixed_y_fine, *popt)

    print("Compute parametrization")
    # Parametrize the gaussian parameters as functions of distance from subsolar latitude
    vid = ~np.isnan(peak_height)
    x_vid = fixed_x[vid]

    peak_amp_popt, _ = curve_fit(quadratic, x_vid, peak_amp[vid], p0=[-1e6, 1e7, 7e10])
    peak_width_popt, _ = curve_fit(quadratic, x_vid, peak_width[vid], p0=[-1, 0, 11])
    peak_height_popt, _ = curve_fit(quadratic, x_vid, peak_height[vid], p0=[1, 0, 45])

    return (
        excited_o2_lut,
        excited_o2_gauss_fit_lut,
        peak_height_popt,
        peak_width_popt,
        peak_amp_popt,
    )


def airglow_lut(indir: str, outfile: str) -> None:
    """
    Use data from:
    Sun, Kang, 2022, "Level 2 data for SCIAMACHY airglow retrieval in 2010"
    https://doi.org/10.7910/DVN/T1WRWQ, Harvard Dataverse, V1
    https://dataverse.harvard.edu/file.xhtml?fileId=6343101&version=1.0

    To build a lookup table for airglow as a function a (height,sza)

    Inputs:
        - indir (str): full path to the input data directory
        - outfile (str): full path to the output LUT file
    """

    data = {}
    for month in range(1, 13):
        file_list = list(Path(os.path.join(indir, "2010", f"{month:0>2}")).rglob("*.nc"))

        print(f"Load input files for month {month:0>2}")
        with ProgressBar():
            results = dask.compute(*[get_info(i) for i in file_list])

        subsolar_latitude = np.concatenate(
            [i["subsolar_latitude"] for i in results], axis=0
        ).reshape(-1, 16)
        lat = np.concatenate([i["latitude"] for i in results], axis=0).reshape(-1, 16)
        sza = np.concatenate([i["solar_zenith_angle"] for i in results], axis=0).reshape(-1, 16)
        tangent_height = np.concatenate([i["tangent_height"] for i in results], axis=0).reshape(
            -1, 16
        )
        excited_o2 = np.concatenate([i["excited_o2"] for i in results], axis=0).reshape(-1, 16)

        lat_dif = lat - subsolar_latitude

        # The airglow column will be maximum at the sub-solar point latitude
        # and decrease away from that latitude
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            mean_lat_dif = np.nanmean(lat_dif, axis=1)
            mean_sza = np.nanmean(sza, axis=1)
            airglow_column = np.trapz(excited_o2, np.ma.masked_array(tangent_height) * 1e5, axis=1)
        data[month] = {}
        data[month]["mean_lat_dif"] = mean_lat_dif
        data[month]["excited_o2_column"] = airglow_column
        data[month]["mean_sza"] = mean_sza
        data[month]["lat_dif"] = lat_dif
        data[month]["sza"] = sza
        data[month]["excited_o2"] = excited_o2
        data[month]["tangent_height"] = tangent_height

    flat_dif = np.array([j for i in range(1, 13) for j in data[i]["lat_dif"].flatten()])
    fsza = np.array([j for i in range(1, 13) for j in data[i]["sza"].flatten()])
    fo2 = np.array([j for i in range(1, 13) for j in data[i]["excited_o2"].flatten()])
    fth = np.array([j for i in range(1, 13) for j in data[i]["tangent_height"].flatten()])

    ids = ~np.isnan(flat_dif) & ~np.isnan(fsza) & ~np.isnan(fth) & ~np.isnan(fo2) & (fsza <= 100)

    # parametrize the relationship of total column vs distance from subsolar latitude
    (
        excited_o2_lut,
        excited_o2_gauss_fit_lut,
        peak_height_popt,
        peak_width_popt,
        peak_amp_popt,
    ) = derive_lut(
        flat_dif[ids],
        fth[ids],
        fo2[ids],
        FIXED_LATDIF,
        FIXED_HEIGHTS,
        FINE_HEIGHTS,
    )

    description = """Lookup table of number density of O2 molecules at singlet delta state
    as a function of altitude and  latitude distance from the subsolar point. Also includes gaussian fits to these
    profiles and the parametrization of the gaussian parameters as functions of solar zenith angle.
    """

    source = """The data used to generate this file was obtained from:
    Sun, Kang, 2022, 'Level 2 data for SCIAMACHY airglow retrieval in 2010'
    https://doi.org/10.7910/DVN/T1WRWQ, Harvard Dataverse, V1
    """

    usage = """Use the coefficients with a 2nd order polynomial e.g.:

    p = peak_altitude_coefficients[:]
    x = latitude_minus_subsolar_latitude
    peak_altitude(x) = p[0]*x**2+p[1]*x+p[2]

    Then you can use a gaussian function to get the parametrized profile for
    a given x and a given altitude h (in km):

    airglow_density = gaussian(h,peak_amplitude(x),peak_altitude(x),peak_width(x))
    """

    # Write the lookup table
    with Dataset(outfile, "w") as nc:
        nc.history = f"Created on {datetime.utcnow()} UTC"
        nc.description = description
        nc.source = source
        nc.usage = usage

        # used to save the parametrized gaussian coefficents
        nc.createDimension("coefficients", 3)
        nc.createVariable("peak_amplitude_coefficients", np.float64, ("coefficients",))
        nc["peak_amplitude_coefficients"][:] = peak_amp_popt
        peak_amp_atts = {
            "standard_name": "peak_amplitude_coefficients",
            "long_name": "peak amplitude coefficients",
            "description": """2nd order polynomial coefficients for the gaussian peak amplitude of
            excited_O2 as a function of latitude distance from the subsolar latitude (X).
            Peak amplitude = c[0]*X**2+c[1]*X+c[2]""",
        }
        nc["peak_amplitude_coefficients"].setncatts(peak_amp_atts)

        nc.createVariable("peak_width_coefficients", np.float64, ("coefficients",))
        nc["peak_width_coefficients"][:] = peak_width_popt
        peak_width_atts = {
            "standard_name": "peak_width_coefficients",
            "long_name": "width coefficients",
            "description": """2nd order polynomial coefficients for the gaussian peak width of
            excited_O2 as a function of latitude distance from the subsolar latitude (X).
            Peak width = c[0]*X**2+c[1]*X+c[2]""",
        }
        nc["peak_width_coefficients"].setncatts(peak_width_atts)

        nc.createVariable("peak_height_coefficients", np.float64, ("coefficients",))
        nc["peak_height_coefficients"][:] = peak_height_popt
        peak_height_atts = {
            "standard_name": "peak_height_coefficients",
            "long_name": "height coefficients",
            "description": """2nd order polynomial coefficients for the gaussian peak height of
            excited_O2 as a function of latitude distance from the subsolar latitude (X).
            Peak height = c[0]*X**2+c[1]*X+c[2]""",
        }
        nc["peak_amplitude_coefficients"].setncatts(peak_height_atts)

        nc.createDimension("latitude_difference", FIXED_LATDIF.size)
        nc.createVariable("latitude_difference", np.float32, dimensions=("latitude_difference",))
        nc["latitude_difference"][:] = FIXED_LATDIF
        latdif_atts = {
            "standard_name": "latitude_difference",
            "long_name": "latitude difference",
            "units": "degrees",
            "description": "latitude minus subsolar latitude",
        }
        nc["latitude_difference"].setncatts(latdif_atts)

        nc.createDimension("height", FIXED_HEIGHTS.size)
        nc.createVariable("height", np.float32, dimensions=("height",))
        nc["height"][:] = FIXED_HEIGHTS
        height_atts = {
            "standard_name": "height",
            "long_name": "height",
            "units": "km",
        }
        nc["height"].setncatts(height_atts)

        nc.createDimension("fine_height", FINE_HEIGHTS.size)
        nc.createVariable("fine_height", np.float32, dimensions=("fine_height",))
        nc["fine_height"][:] = FINE_HEIGHTS
        height_atts = {
            "standard_name": "fine_height",
            "long_name": "fine height",
            "units": "km",
        }
        nc["height"].setncatts(height_atts)

        nc.createVariable("excited_o2", np.float32, dimensions=("height", "latitude_difference"))
        nc["excited_o2"][:] = excited_o2_lut
        excited_o2_atts = {
            "standard_name": "excited_o2",
            "long_name": "excited o2",
            "units": "molec/cm3",
            "description": "number density of O2 molecules at singlet delta state",
        }
        nc["excited_o2"].setncatts(excited_o2_atts)

        nc.createVariable(
            "excited_o2_gauss_fit", np.float32, dimensions=("fine_height", "latitude_difference")
        )
        nc["excited_o2_gauss_fit"][:] = excited_o2_gauss_fit_lut
        excited_o2_gauss_fit_atts = {
            "standard_name": "excited_o2_gauss_fit",
            "long_name": "excited o2 gauss fit",
            "units": "molec/cm3",
            "description": "gauss fit to the number density of O2 molecules at singlet delta state",
        }
        nc["excited_o2_gauss_fit"].setncatts(excited_o2_gauss_fit_atts)
    print(f"DONE: {outfile}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-i",
        "--indir",
        help="full path to input directory",
    )
    parser.add_argument(
        "-o",
        "--outfile",
        default="SCIAMACHY_airglow_lut.nc",
        help="full path to the output LUT file",
    )
    args = parser.parse_args()

    airglow_lut(args.indir, args.outfile)


if __name__ == "__main__":
    main()
