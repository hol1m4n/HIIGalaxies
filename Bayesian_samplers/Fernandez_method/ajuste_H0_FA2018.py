#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Escalera L-sigma de Fernandez Arenas et al. (2018), seccion 6.

Convencion: log10 L(Hbeta) = alpha + beta * log10 sigma.
En el articulo: alpha_articulo = beta_aqui; Zp = alpha_aqui.
L en erg/s; flujo en erg/s/cm^2; sigma en km/s; H0 en km/s/Mpc.

Instalar: python -m pip install numpy pandas 'scipy<1.19'
Ejecutar:
  python ajuste_H0_FA2018.py Compilation2026_trunc.csv
  python ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance linear
  python ajuste_H0_FA2018.py Compilation2026_trunc.csv --zmax 0.1
  python ajuste_H0_FA2018.py Compilation2026_trunc.csv --include-z-errors

ALCANCE Y DECISIONES EXPLICITAS
* Ajuste secuencial, NO ajuste simultaneo de alpha, beta, H0.
* ODR con errores en ambos ejes para determinar beta. Seccion 6 no
  identifica un programa concreto de regresion; ODR es nuestra eleccion.
* Errores ODR reescalados por varianza residual (sd_beta de scipy).
* Pesos de anclas: ecuacion 10 expresada en logaritmos, consistente con
  ecuacion 8. Los terminos escritos como sigma-<sigma> en ecuaciones
  10 y 13 se interpretan como log_sigma-<log_sigma>.
* Error formal del punto cero: sqrt(1/sum(W)). Es una eleccion explicita;
  seccion 6 no da una receta unica para delta Zp.
* Ecuacion 13: aproximacion diagonal de errores predictivos. No es una
  propagacion conjunta exacta: la pendiente, el punto cero y los modulos
  compartidos por GEHR de la misma galaxia generan correlaciones.
* Por defecto se sigue la expresion escrita de ecuacion 13, sin termino
  adicional de redshift. --include-z-errors lo agrega tanto al ajuste
  inicial como al final. No se inventa una velocidad peculiar.
* No se ajusta dispersion intrinseca ni se modifica el flujo: debe venir
  corregido por extincion. No hay EW para corregir evolucion estelar.
* RMS = sqrt(mean(residuo**2)), sin ponderacion, en dex salvo RMS_mu.
* chi2_red_H0 = sum(residuo_mu**2/var_mu)/(N_HIIG-1). Es un diagnostico
  condicional/aproximado: beta se obtuvo de estas mismas galaxias.
  No equivale a un chi2 con grados de libertad exactos de un ajuste global.
* Q_ec11 = chi2_residuos + sum(log(var_mu)); Q NO es un chi2 de bondad
  de ajuste. Se entregan ambos para no confundirlos.
* Los intervalos H0 de Delta Q=1 son formales bajo esta aproximacion;
  no incluyen sistematicos ni las correlaciones entre objetos.
"""
import argparse
import json
import warnings
from pathlib import Path
from astropy.table import Table

import numpy as np
import pandas as pd
from scipy.integrate import quad
# SciPy 1.17 anuncia la retirada de odr en 1.19: por eso se fija <1.19.
with warnings.catch_warnings():
    warnings.simplefilter('ignore', DeprecationWarning)
    from scipy.odr import ODR, Model, RealData

C_KMS = 299792.458
MPC_CM = 3.0856775814913673e24
LOG4PI = np.log10(4.0 * np.pi)
# mu = 5 log10(D_cm) + K_MU = 5 log10(D_Mpc) + 25.
# Es indispensable esta conversion: la ecuacion 12 omite la constante
# de unidades cuando se lee literalmente con flujos cgs y L en erg/s.
K_MU = 25.0 - 5.0 * np.log10(MPC_CM)
NUMERIC = ['index', 'z_or_mu', 'e_z_or_e_mu', 'log_sigma',
           'e_log_sigma', 'log_f_Hbeta', 'e_log_f_Hbeta', 'origin_id']


def group_reader(DF=None, group=None, error_kind = 'sigma_W'):
    DF_pd = DF
    df_group = pd.read_csv(group)
    galaxies_in_group = df_group['galaxy'].unique()
    filtro = DF_pd[DF_pd['GEHR_id'].isin(galaxies_in_group) | (DF_pd['origin_id'] > 0.0)].copy()
    filtro = filtro.merge(
        df_group[['galaxy', 'mu_W', f'{error_kind}']], 
        left_on='GEHR_id', 
        right_on='galaxy', 
        how='left'
    )
    coincide = filtro['mu_W'].notna()
    filtro.loc[coincide, 'z_or_mu'] = filtro.loc[coincide, 'mu_W']
    filtro.loc[coincide, 'e_z_or_e_mu'] = filtro.loc[coincide, f'{error_kind}']
    filtro = filtro.drop(columns=['galaxy', 'mu_W', f'{error_kind}'])
    return filtro


def read_sample(path, zmax=None, GEHRbase=None):
    """Lee comentarios # y selecciona exclusivamente origen 0 y 1."""
    df_ini = pd.read_csv(path, comment='#', skipinitialspace=True)
    df = group_reader(df_ini, GEHRbase) if GEHRbase is not None else df_ini
    df.columns = df.columns.str.strip()
    missing = set(NUMERIC) - set(df.columns)
    if missing:
        raise ValueError(f'Faltan columnas: {sorted(missing)}')
    for name in NUMERIC:
        df[name] = pd.to_numeric(df[name], errors='raise')
    if not np.isfinite(df[NUMERIC].to_numpy()).all():
        raise ValueError('Hay NaN o infinitos: revisar la tabla antes de ajustar.')
    for name in ['e_log_sigma', 'e_log_f_Hbeta']:
        if (df[name] <= 0).any():
            raise ValueError(f'{name} debe ser estrictamente positivo.')
    if (df.e_z_or_e_mu < 0).any():
        raise ValueError('Las incertidumbres de z/mu no pueden ser negativas.')
    anchor = df.loc[df.origin_id == 0].copy()
    hiig = df.loc[df.origin_id == 1].copy()
    if (hiig.z_or_mu <= 0).any():
        raise ValueError('Los redshifts HIIG deben ser positivos.')
    if zmax is not None:
        hiig = hiig.loc[hiig.z_or_mu < zmax].copy()
    if len(anchor) < 2 or len(hiig) < 3:
        raise ValueError('Se requieren >=2 anclas y >=3 HIIG.')
    return anchor, hiig


def distance_and_derivative(z, h0, distance='lcdm', om=0.29):
    """D_L en Mpc y d ln(D_L)/dz. LCDM plana, sin radiacion.

    Omega_Lambda=0.71 por defecto, como en el articulo. H0 solo cambia
    la escala, D_L proporcional a 1/H0; esto permite un minimo analitico.
    """
    z = np.asarray(z, dtype=float)
    if distance == 'linear':
        return C_KMS*z/h0, 1.0/z
    def inv_e(t):
        return 1.0 / np.sqrt(om*(1+t)**3 + 1-om)
    integ = np.array([quad(inv_e, 0, zi, epsabs=1e-11)[0] for zi in z])
    dl = C_KMS/h0 * (1+z)*integ
    derivative = 1.0/(1+z) + inv_e(z)/integ
    return dl, derivative


def rms(residual):
    return float(np.sqrt(np.mean(np.asarray(residual)**2)))


def fit(anchor, hiig, distance='lcdm', om=0.30, href=70., include_z=False):
    """Implementa las tres etapas y devuelve resumen y residuos por objeto."""
    x = hiig.log_sigma.to_numpy()
    sx = hiig.e_log_sigma.to_numpy()
    f = hiig.log_f_Hbeta.to_numpy()
    sf = hiig.e_log_f_Hbeta.to_numpy()
    z = hiig.z_or_mu.to_numpy()
    ez = hiig.e_z_or_e_mu.to_numpy()
    dl_ref, dln_dz = distance_and_derivative(z, href, distance, om)
    mu_ref = 5*np.log10(dl_ref) + 25
    y = f + LOG4PI + 2*np.log10(dl_ref*MPC_CM)
    # Error luminosidad: log L = log F + 2 log D + log(4 pi).
    var_mu_z = (5/np.log(10) * dln_dz * ez)**2 if include_z else np.zeros(len(x))
    sy = np.sqrt(sf**2 + 0.16*var_mu_z)

    # 1. Pendiente HIIG. Href es arbitrario: cambia solo el intercepto.
    # Centramos x para mejorar el condicionamiento numerico de ODR.
    xp = float(np.mean(x))
    model = Model(lambda p, xx: p[0] + p[1]*(xx-xp))
    odr = ODR(RealData(x, y, sx=sx, sy=sy), model,
              beta0=[float(np.mean(y)), 5.0], maxit=1000).run()
    if odr.info not in (1, 2, 3):
        raise RuntimeError(f'ODR no convergio: {odr.stopreason}')
    intercept_pivot, beta = odr.beta
    e_beta = float(np.sqrt(odr.cov_beta[1, 1])) #e_beta = float(odr.sd_beta[1])
    a_hiig_ref = float(intercept_pivot-beta*xp)
    residual_hiig = y-(a_hiig_ref+beta*x)

    # 2. Luminosidades independientes de H0 para GEHR y pesos ec. 10.
    xa = anchor.log_sigma.to_numpy()
    sxa = anchor.e_log_sigma.to_numpy()
    fa = anchor.log_f_Hbeta.to_numpy()
    sfa = anchor.e_log_f_Hbeta.to_numpy()
    mua = anchor.z_or_mu.to_numpy()
    emua = anchor.e_z_or_e_mu.to_numpy()
    ya = fa + LOG4PI + 2*np.log10(MPC_CM) + 0.4*(mua-25)
    sya2 = sfa**2 + (0.4*emua)**2
    va = sya2 + (beta*sxa)**2 + e_beta**2*(xa-xp)**2
    wa = 1.0/va
    # Puntos cero individuales de las anclas.
    zp_individual = ya - beta * xa

    # Punto cero: ecuación (9).
    alpha = float(np.average(zp_individual, weights=wa))

    # Conservamos el error formal de la media bajo independencia.
    e_alpha_mean = float(1.0 / np.sqrt(np.sum(wa)))

    # Dispersión ponderada de las anclas: NO es el error de la media.
    scatter_zp = float(
        np.sqrt(np.average((zp_individual - alpha)**2, weights=wa))
    )

    # HIPÓTESIS DE RECONSTRUCCIÓN:
    # usar la dispersión de calibración como término predictivo en ec. (13).
    # La sección 6 no establece explícitamente esta receta.
    e_alpha = scatter_zp

    # 3. Modulos del indicador de distancia y pesos de ecuacion 13.
    mu_di = 2.5*(alpha+beta*x-f-LOG4PI) + K_MU
    var_mu = 6.25*(e_alpha**2 + sf**2 + (beta*sx)**2
                  + e_beta**2*(x-xp)**2) + var_mu_z
    w = 1.0/var_mu
    # mu_model(H0) = mu_ref - 5 log10(H0/Href).
    # Definimos t=5 log10(H0/Href). Q=sum[w*(mu_di-mu_ref+t)^2+ln(var)].
    # El minimo analitico es equivalente a minimizar ec. 11 numericamente.
    ##  delta_ref = mu_di-mu_ref
    ##  tbest = -float(np.sum(w*delta_ref)/np.sum(w))
    ##  h0 = float(href*10**(tbest/5))
    ##  sigma_t = float(1/np.sqrt(np.sum(w)))  # Delta Q=1, exacto para Q(t).
    ##  hlo, hhi = href*10**((tbest+np.array([-sigma_t, sigma_t]))/5)

    delta_ref = mu_di - mu_ref

    tbest = -float(np.average(delta_ref, weights=w))
    h0 = float(href * 10**(tbest / 5.0))

    # Intervalo formal con las varianzas fijadas.
    sigma_t_formal = float(1.0 / np.sqrt(np.sum(w)))

    # Residuos en el mínimo.
    residual_mu_best = delta_ref + tbest
    chi2_raw = float(np.sum(w * residual_mu_best**2))
    dof_conditional = len(x) - 1

    # SUPUESTO OPCIONAL: estimar una escala global de ruido.
    # False: intervalo formal original.
    # True: intervalo reescalado por la dispersión de los residuos.
    RESCALE_H0_ERRORS = True

    noise_scale = (
        np.sqrt(chi2_raw / dof_conditional)
        if RESCALE_H0_ERRORS else 1.0
    )

    sigma_t = sigma_t_formal * noise_scale

    hlo, hhi = href * 10**(
        (tbest + np.array([-sigma_t, sigma_t])) / 5.0
    )



    mu_model = mu_ref-tbest
    residual_mu = mu_di-mu_model
    chi2 = float(np.sum(residual_mu**2/var_mu))
    q11 = float(chi2+np.sum(np.log(var_mu)))
    # Luminosidad observada con la distancia del H0 recien obtenido.
    y_h0 = y-2*np.log10(h0/href)
    residual_di = y_h0-(alpha+beta*x)
    residual_anchor = ya-(alpha+beta*xa)

    summary = dict(
        N_GEHR=len(anchor), N_HIIG=len(hiig), distance=distance,
        Omega_m=om if distance == 'lcdm' else None,
        include_z_errors=include_z, Href=href,
        alpha=alpha, e_alpha_formal=e_alpha,
        e_alpha_mean_independent=e_alpha_mean,
        scatter_Zp_weighted_dex=scatter_zp,
        H0_noise_scale=float(noise_scale),
        H0_errors_rescaled=RESCALE_H0_ERRORS,
        beta=float(beta), e_beta_ODR=e_beta,
        H0=h0, e_H0_minus=float(h0-hlo), e_H0_plus=float(hhi-h0),
        RMS_HIIG_dex=rms(residual_hiig), RMS_DI_dex=rms(residual_di),
        RMS_GEHR_dex=rms(residual_anchor), RMS_mu_mag=rms(residual_mu),
        chi2_residuos_H0=chi2, dof_H0_condicional=len(hiig)-1,
        chi2_red_H0_condicional=chi2/(len(hiig)-1), Q_ec11=q11,
        Q_ec11_div_Nminus1=q11/(len(hiig)-1),
        chi2_red_ODR=float(odr.res_var),
        intercepto_HIIG_a_Href=a_hiig_ref,
        error_model='Aproximacion diagonal ec.8/10/13; error Zp=1/sqrt(sum W)')
    # Residuos auditables: facilita localizar valores atipicos sin excluirlos.
    details = hiig.copy()
    details['mu_DI'] = mu_di
    details['mu_model'] = mu_model
    details['e_mu_total'] = np.sqrt(var_mu)
    details['residuo_mu'] = residual_mu
    details['residuo_logL_DI'] = residual_di
    details['residuo_logL_HIIG'] = residual_hiig
    details['contrib_chi2'] = residual_mu**2/var_mu
    return summary, details


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                    formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--distance', choices=['lcdm', 'linear'], default='lcdm')
    parser.add_argument('--om', type=float, default=0.30)
    parser.add_argument('--href', type=float, default=70.)
    parser.add_argument('--zmax', type=float, default=None,
                        help='Corte estricto z<zmax; por defecto usa las 107 HIIG.')
    parser.add_argument('--include-z-errors', action='store_true')
    parser.add_argument('--out', type=Path, default=Path('resultados_FA2018'))
    parser.add_argument('--GEHRbase', type=Path, default=Path('Standard.csv'))
    args = parser.parse_args()
    if args.href <= 0 or not 0 <= args.om <= 1:
        parser.error('Se requiere Href>0 y 0<=Omega_m<=1.')
    anchor, hiig = read_sample(args.csv, args.zmax, args.GEHRbase)
    summary, details = fit(anchor, hiig, args.distance, args.om,
                           args.href, args.include_z_errors)
    summary['zmax'] = args.zmax
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'resumen.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    details.to_csv(args.out/'residuos_HIIG.csv', index=False)
    print(json.dumps(summary, indent=2))
    print('\nErrores formales bajo la aproximacion diagonal; no incluyen sistematicos.')
    print(f'Archivos guardados en {args.out.resolve()}')


if __name__ == '__main__':
    main()


'''
python3 ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance lcdm --out Standard_S2C14L --GEHRbase Standard.csv --zmax 0.1
python3 ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance linear --out Standard_S2C14l --GEHRbase Standard.csv --zmax 0.1

python3 ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance lcdm --out Standard_L --GEHRbase Standard.csv
python3 ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance lcdm --out Joint_L --GEHRbase Joint_eR_recal.csv
python3 ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance lcdm --out PLRC_all_L --GEHRbase PLRC_all_eR_recal.csv
python3 ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance lcdm --out PLRC_nZr_L --GEHRbase PLRC_nZ_eR_recal.csv
python3 ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance lcdm --out PLRC_nZt_L --GEHRbase PLRC_nZ_eT_recal.csv
python3 ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance lcdm --out PLRC_Zr_L --GEHRbase PLRC_Z_eR_recal.csv
python3 ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance lcdm --out PLRC_Zt_L --GEHRbase PLRC_Z_eT_recal.csv
python3 ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance lcdm --out TRGB_r_L --GEHRbase TRGB_eR_recal.csv

python3 ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance linear --out Standard_l --GEHRbase Standard.csv
python3 ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance linear --out Joint_l --GEHRbase Joint_eR_recal.csv
python3 ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance linear --out PLRC_all_l --GEHRbase PLRC_all_eR_recal.csv
python3 ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance linear --out PLRC_nZr_l --GEHRbase PLRC_nZ_eR_recal.csv
python3 ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance linear --out PLRC_nZt_l --GEHRbase PLRC_nZ_eT_recal.csv
python3 ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance linear --out PLRC_Zr_l --GEHRbase PLRC_Z_eR_recal.csv
python3 ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance linear --out PLRC_Zt_l --GEHRbase PLRC_Z_eT_recal.csv
python3 ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance linear --out TRGB_r_l --GEHRbase TRGB_eR_recal.csv

python3 ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance lcdm --include-z-errors --out Standard_Lzer --GEHRbase Standard.csv
python3 ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance lcdm --include-z-errors --out Joint_Lzer --GEHRbase Joint_eR_recal.csv
python3 ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance lcdm --include-z-errors --out PLRC_all_Lzer --GEHRbase PLRC_all_eR_recal.csv
python3 ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance lcdm --include-z-errors --out PLRC_nZr_Lzer --GEHRbase PLRC_nZ_eR_recal.csv
python3 ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance lcdm --include-z-errors --out PLRC_nZt_Lzer --GEHRbase PLRC_nZ_eT_recal.csv
python3 ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance lcdm --include-z-errors --out PLRC_Zr_Lzer --GEHRbase PLRC_Z_eR_recal.csv
python3 ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance lcdm --include-z-errors --out PLRC_Zt_Lzer --GEHRbase PLRC_Z_eT_recal.csv
python3 ajuste_H0_FA2018.py Compilation2026_trunc.csv --distance lcdm --include-z-errors --out TRGB_r_Lzer --GEHRbase TRGB_eR_recal.csv
'''