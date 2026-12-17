/* Four-phase 8/6 switched reluctance motor fed by an asymmetric half-bridge converter.
 *
 * Fixed-step (Euler) simulation of the winding currents, the converter, the DC bus, the
 * speed controller and the mechanics. Called from drive.py through ctypes.
 *
 * Phases are numbered 0..3 (A..D). In the leg of one phase
 *     upper switch:  positive rail -> terminal 1        lower diode: negative rail -> terminal 1
 *     winding:       terminal 1 -> terminal 2
 *     lower switch:  terminal 2 -> negative rail        upper diode: terminal 2 -> positive rail
 * The voltage sensor measures terminal 2 against the negative rail.
 */
#include <math.h>

#define N_ANGLE   241            /* rotor angles 0..60 deg, step 0.25 deg */
#define N_CURRENT 251            /* currents 0..25 A, step 0.1 A          */
#define N_TABLE   9
/* Table entries of an excited phase at (angle from its aligned position, current):
 *   0  d psi / d i           1  d psi / d theta          2  torque
 *   3..5  d psi_m / d i      6..8  d psi_m / d theta
 * where psi_m is the flux sent into the phase that is 1, 2 or 3 places further. */

#define N_OUT 22                 /* columns of the output, see the end of the loop */

static void interpolate(const float *table, double angle, double current, double *value)
{
    double u = angle / 0.25, v = current / 0.1;
    int a = (int)u, b = (int)v;
    if (a > N_ANGLE - 2)   a = N_ANGLE - 2;
    if (b > N_CURRENT - 2) b = N_CURRENT - 2;
    double fa = u - a, fb = v - b;
    const float *p00 = table + ((long)a * N_CURRENT + b) * N_TABLE, *p01 = p00 + N_TABLE;
    const float *p10 = p00 + (long)N_CURRENT * N_TABLE,             *p11 = p10 + N_TABLE;
    double w00 = (1 - fa) * (1 - fb), w01 = (1 - fa) * fb, w10 = fa * (1 - fb), w11 = fa * fb;
    for (int t = 0; t < N_TABLE; t++)
        value[t] = w00 * p00[t] + w01 * p01[t] + w10 * p10[t] + w11 * p11[t];
}

/* Gauss-Jordan elimination with partial pivoting; the solution ends in column n. */
static void solve(double A[4][5], int n)
{
    for (int c = 0; c < n; c++) {
        int m = c;
        for (int r = c + 1; r < n; r++) if (fabs(A[r][c]) > fabs(A[m][c])) m = r;
        if (m != c) for (int k = c; k <= n; k++) { double t = A[c][k]; A[c][k] = A[m][k]; A[m][k] = t; }
        for (int r = 0; r < n; r++)
            if (r != c) { double f = A[r][c] / A[c][c]; for (int k = c; k <= n; k++) A[r][k] -= f * A[c][k]; }
    }
    for (int r = 0; r < n; r++) A[r][n] /= A[r][r];
}

long drive(const float *table, const double *p, int every, float *out, long max_rows)
{
    /* ---- parameters, in the order of NAMES in drive.py */
    double Vs = p[0], ripple = p[1], f_ripple = p[2], R_source = p[3], C_bus = p[4];
    double Vce0 = p[5], Rce = p[6], Vf0 = p[7], Rf = p[8];          /* IGBT and diode on state   */
    double R = p[9], J = p[10], B = p[11], T_load = p[12], w_ref = p[13];
    double Kp = p[14], Ki = p[15], I_limit = p[16], band = p[17];   /* speed PI, current band    */
    double angle_on = p[18], angle_off = p[19], angle = p[20];      /* degrees                   */
    double t_end = p[21], dt = p[22];
    int    control_every = (int)p[23];                              /* steps per control period  */
    double t_record = p[24];
    int    fault = (int)p[25];                                      /* 0 healthy, 1..8 = T1..T8  */
    double t_fault = p[26], coupling = p[27];                       /* coupling: 1 on, 0 off     */
    double Ct = p[28], g = p[29];                                   /* terminal capacitance, leakage conductance per device */
    double g_sensor[2] = { p[30], p[31] };                          /* two sensors are computed side by side */
    int    ideal_bus = (int)p[32], fixed_speed = (int)p[33];
    const double *sign = p + 34;                                    /* sign[4k+j]: sign of the flux that phase j sends into phase k */

    /* ---- state */
    double i[4] = {0}, di[4] = {0}, v_induced[4] = {0}, v_winding[4] = {0};
    double w = fixed_speed ? w_ref : 0, integral = 0, i_ref = 0, Vb = Vs;
    double v_common[2][4], v_terminal[2][4];                        /* mean of both terminals, terminal 2 */
    int    request[4] = {0}, upper[4] = {0}, lower[4] = {0}, gated[4] = {0};
    long   rows = 0, steps = (long)(t_end / dt + 0.5);
    for (int s = 0; s < 2; s++) for (int k = 0; k < 4; k++) v_common[s][k] = v_terminal[s][k] = Vs / 2;

    for (long step = 0; step < steps; step++) {
        double t = step * dt, angle_k[4], q[4][N_TABLE];
        for (int k = 0; k < 4; k++) {
            angle_k[k] = fmod(angle - 15.0 * k + 600.0, 60.0);      /* phases are 15 deg apart   */
            interpolate(table, angle_k[k], i[k], q[k]);
        }

        /* ---- controller: PI speed loop, hysteresis current control, fixed firing angles */
        if (step % control_every == 0) {
            if (!fixed_speed) {
                double e = w_ref - w, u = Kp * e + integral;
                if (!((u > I_limit && e > 0) || (u < 0 && e < 0))) integral += Ki * e * dt * control_every;
                i_ref = Kp * e + integral;
            } else i_ref = I_limit;
            if (i_ref < 0) i_ref = 0;
            if (i_ref > I_limit) i_ref = I_limit;
            for (int k = 0; k < 4; k++) {
                double e = i_ref - i[k];
                if (e > band) request[k] = 1; else if (e < -band) request[k] = 0;
                int gate = request[k] && angle_k[k] >= angle_on && angle_k[k] < angle_off;
                upper[k] = lower[k] = gate;
                if (t >= t_fault) {                                 /* the open switch ignores its gate */
                    if (fault == 2 * k + 1) upper[k] = 0;
                    if (fault == 2 * k + 2) lower[k] = 0;
                }
            }
        }

        /* ---- a current too small to charge the terminal capacitance dies at turn-off and the terminals keep their potential */
        for (int k = 0; k < 4; k++) {
            int now = upper[k] || lower[k];
            if (!now && gated[k] && i[k] > 0 && i[k] * i[k] * q[k][0] < Ct * Vb * Vb) i[k] = 0;
            gated[k] = now;
        }

        /* ---- voltage across each winding while it conducts */
        int conducting[4]; double va[4];
        for (int k = 0; k < 4; k++) {
            double ik = i[k];
            int both = upper[k] && lower[k], one = upper[k] != lower[k];
            va[k] = both ? Vb - 2 * (Vce0 + Rce * ik)                         /* magnetizing        */
                  : one  ? -(Vce0 + Vf0 + (Rce + Rf) * ik)                    /* freewheeling       */
                         : -(Vb + 2 * (Vf0 + Rf * ik));                       /* return to the bus  */
            conducting[k] = ik > 0 || both || v_induced[k] < va[k];
        }

        /* ---- current derivatives of the conducting phases, with mutual flux; a phase whose current would become negative blocks */
        for (int attempt = 0; attempt < 4; attempt++) {
            int id[4], m = 0;
            for (int k = 0; k < 4; k++) { di[k] = 0; if (conducting[k]) id[m++] = k; }
            if (!m) break;
            double A[4][5];
            for (int r = 0; r < m; r++) {
                int k = id[r];
                double E = q[k][1];
                for (int c = 0; c < m; c++) {
                    int j = id[c];
                    if (j == k) A[r][c] = q[k][0];
                    else {
                        int f = (k - j + 4) % 4;
                        A[r][c] = coupling * sign[4 * k + j] * q[j][2 + f];
                        E += coupling * sign[4 * k + j] * q[j][5 + f];
                    }
                }
                A[r][m] = va[k] - R * i[k] - w * E;
            }
            solve(A, m);
            int blocked = 0;
            for (int r = 0; r < m; r++) {
                di[id[r]] = A[r][m];
                if (i[id[r]] <= 0 && A[r][m] <= 0) { conducting[id[r]] = 0; blocked = 1; }
            }
            if (!blocked) break;
            for (int k = 0; k < 4; k++) if (!conducting[k]) di[k] = 0;
        }

        /* ---- torque, with the part due to mutual flux */
        double Te = 0, i_bus = 0;
        for (int k = 0; k < 4; k++) {
            Te += q[k][2];
            for (int j = 0; j < 4; j++) if (j != k) Te += 0.5 * coupling * sign[4 * k + j] * i[k] * q[j][5 + (k - j + 4) % 4];
        }

        /* ---- terminal voltages */
        for (int k = 0; k < 4; k++) {
            v_induced[k] = 0;
            for (int j = 0; j < 4; j++) if (j != k) {
                int f = (k - j + 4) % 4;
                v_induced[k] += coupling * sign[4 * k + j] * (q[j][2 + f] * di[j] + w * q[j][5 + f]);
            }
            int both = upper[k] && lower[k], one = upper[k] != lower[k];
            if (conducting[k] && (i[k] > 0 || di[k] > 0)) {         /* fixed by the conducting devices */
                v_winding[k] = va[k];
                double v2 = both || (one && lower[k]) ? Vce0 + Rce * i[k] : Vb + Vf0 + Rf * i[k];
                for (int s = 0; s < 2; s++) { v_terminal[s][k] = v2; v_common[s][k] = v2 + va[k] / 2; }
                i_bus += both ? i[k] : one ? 0 : -i[k];
            } else {                                                /* no current: clamped by the switch that is on, or floating */
                double vi = v_induced[k];
                v_winding[k] = vi;
                for (int s = 0; s < 2; s++) {
                    double v2;
                    if (lower[k]) v2 = Vce0;
                    else if (upper[k]) { v2 = Vb - Vce0 - vi; if (v2 > Vb + Vf0) v2 = Vb + Vf0; }
                    else {                                          /* leakage of four devices, capacitance, sensor at terminal 2 */
                        double v = v_common[s][k];
                        v -= dt / Ct * (4 * g * v - 2 * g * Vb + g_sensor[s] * (v - vi / 2));
                        v2 = v - vi / 2;
                    }
                    double v1 = v2 + vi;                            /* diodes keep both terminals between the rails */
                    if (v1 < -Vf0)     { v2 += -Vf0 - v1;    v1 = -Vf0; }
                    if (v2 > Vb + Vf0) { v2 = Vb + Vf0;      v1 = v2 + vi; }
                    if (v2 < -Vf0)     { v2 = -Vf0;          v1 = v2 + vi; }
                    if (v1 > Vb + Vf0) { v1 = Vb + Vf0;      v2 = v1 - vi; }
                    v_terminal[s][k] = v2; v_common[s][k] = (v1 + v2) / 2;
                }
            }
        }

        /* ---- output */
        if (t >= t_record && step % every == 0 && rows < max_rows) {
            float *o = out + rows * N_OUT;
            o[0] = t;
            for (int k = 0; k < 4; k++) {
                o[1 + k] = i[k];                                    /* phase currents            */
                o[5 + k] = v_terminal[0][k];                        /* terminal 2, first sensor  */
                o[9 + k] = v_terminal[1][k];                        /* terminal 2, second sensor */
                o[16 + k] = upper[k] + 2 * lower[k];                /* switches that conduct     */
            }
            o[13] = v_winding[1];                                   /* across the winding of B   */
            o[14] = Vb; o[15] = w * 9.549296585513721; o[20] = Te; o[21] = angle;
            rows++;
        }

        /* ---- integration */
        for (int k = 0; k < 4; k++) {
            i[k] += dt * di[k];
            if (i[k] < 0 || !conducting[k]) i[k] = 0;
            if (i[k] > 24.9) i[k] = 24.9;                           /* end of the table, never reached in the campaign */
        }
        double v_supply = Vs + ripple * sin(6.283185307 * f_ripple * t);
        if (ideal_bus) Vb = v_supply;
        else {
            double i_supply = (v_supply - Vb) / R_source;
            if (i_supply < 0) i_supply = 0;                         /* the supply cannot take current back */
            Vb += dt * (i_supply - i_bus) / C_bus;
        }
        if (!fixed_speed) w += dt * (Te - T_load - B * w) / J;
        angle += w * 57.29577951308232 * dt;
        angle -= 360 * floor(angle / 360);
    }
    return rows;
}
