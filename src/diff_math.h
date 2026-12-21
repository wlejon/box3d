// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

// Internal linear-algebra & rigid-body kinematics VJP helpers for diff_backward.c.
#pragma once

#include "box3d/diff.h"

#include <math.h>
#include <string.h>

static void b3DiffAngleToQuatVjp( const double q[4], const double g[3], double gq[4] )
{
	const double u[3] = { q[0], q[1], q[2] }, w = q[3];
	double gxu[3] = { g[1] * u[2] - g[2] * u[1], g[2] * u[0] - g[0] * u[2], g[0] * u[1] - g[1] * u[0] };
	for ( int k = 0; k < 3; ++k )
	{
		gq[k] += 2.0 * ( w * g[k] + gxu[k] );
	}
	gq[3] -= 2.0 * ( u[0] * g[0] + u[1] * g[1] + u[2] * g[2] );
}

static void b3DiffQuatMatrix( const double q[4], double R[9] )
{
	const double x = q[0], y = q[1], z = q[2], w = q[3];
	R[0] = 1 - 2 * ( y * y + z * z );
	R[1] = 2 * ( x * y - w * z );
	R[2] = 2 * ( x * z + w * y );
	R[3] = 2 * ( x * y + w * z );
	R[4] = 1 - 2 * ( x * x + z * z );
	R[5] = 2 * ( y * z - w * x );
	R[6] = 2 * ( x * z - w * y );
	R[7] = 2 * ( y * z + w * x );
	R[8] = 1 - 2 * ( x * x + y * y );
}

static void b3DiffMul3( const double* M, const double* v, double* out, bool transposed )
{
	for ( int r = 0; r < 3; ++r )
	{
		out[r] = transposed ? M[r] * v[0] + M[3 + r] * v[1] + M[6 + r] * v[2]
							: M[3 * r] * v[0] + M[3 * r + 1] * v[1] + M[3 * r + 2] * v[2];
	}
}

static bool b3DiffSolve3( const double* M, const double* b, double* x )
{
	const double c00 = M[4] * M[8] - M[5] * M[7], c01 = M[5] * M[6] - M[3] * M[8], c02 = M[3] * M[7] - M[4] * M[6];
	const double det = M[0] * c00 + M[1] * c01 + M[2] * c02;
	if ( fabs( det ) < 1e-300 )
	{
		return false;
	}
	const double inv[9] = {
		c00, M[2] * M[7] - M[1] * M[8], M[1] * M[5] - M[2] * M[4], c01, M[0] * M[8] - M[2] * M[6],
		M[2] * M[3] - M[0] * M[5], c02, M[1] * M[6] - M[0] * M[7], M[0] * M[4] - M[1] * M[3],
	};
	for ( int r = 0; r < 3; ++r )
	{
		x[r] = ( inv[3 * r] * b[0] + inv[3 * r + 1] * b[1] + inv[3 * r + 2] * b[2] ) / det;
	}
	return true;
}

static void b3DiffGyroJacobian( const float* Ilocal, const double w2[3], double h, double J[9] )
{
	double I[9], Iw[3];
	for ( int k = 0; k < 9; ++k )
	{
		I[k] = Ilocal[k];
	}
	b3DiffMul3( I, w2, Iw, false );
	for ( int c = 0; c < 3; ++c )
	{
		const double col[3] = { I[c], I[3 + c], I[6 + c] };
		const double wxc[3] = { w2[1] * col[2] - w2[2] * col[1], w2[2] * col[0] - w2[0] * col[2], w2[0] * col[1] - w2[1] * col[0] };
		for ( int r = 0; r < 3; ++r )
		{
			J[3 * r + c] = I[3 * r + c] + h * wxc[r];
		}
	}
	J[1] -= h * -Iw[2];
	J[2] -= h * Iw[1];
	J[3] -= h * Iw[2];
	J[5] -= h * -Iw[0];
	J[6] -= h * -Iw[1];
	J[7] -= h * Iw[0];
}

static void b3DiffGyroForward( const b3DiffBodyState* s, const double R[9], double h, double w[3], double w2Out[3] )
{
	double w1[3], w2[3], I[9], Iw[3], J[9], res[3], dx[3];
	for ( int k = 0; k < 9; ++k )
	{
		I[k] = s->inertiaLocal[k];
	}
	b3DiffMul3( R, w, w1, true );
	memcpy( w2, w1, sizeof( w2 ) );
	for ( int it = 0; it < 4; ++it )
	{
		b3DiffMul3( I, w2, Iw, false );
		double d[3] = { w2[0] - w1[0], w2[1] - w1[1], w2[2] - w1[2] }, Id[3];
		b3DiffMul3( I, d, Id, false );
		res[0] = Id[0] + h * ( w2[1] * Iw[2] - w2[2] * Iw[1] );
		res[1] = Id[1] + h * ( w2[2] * Iw[0] - w2[0] * Iw[2] );
		res[2] = Id[2] + h * ( w2[0] * Iw[1] - w2[1] * Iw[0] );
		b3DiffGyroJacobian( s->inertiaLocal, w2, h, J );
		if ( b3DiffSolve3( J, res, dx ) == false )
		{
			break;
		}
		for ( int k = 0; k < 3; ++k )
		{
			w2[k] -= dx[k];
		}
	}
	memcpy( w2Out, w2, sizeof( w2 ) );
	b3DiffMul3( R, w2, w, false );
}

static void b3DiffGyroVjp( const b3DiffBodyState* s, const double R[9], const double w2[3], double h, double g[3] )
{
	double J[9], JT[9], gl[3], y[3], I[9];
	b3DiffGyroJacobian( s->inertiaLocal, w2, h, J );
	for ( int r = 0; r < 3; ++r )
	{
		for ( int c = 0; c < 3; ++c )
		{
			JT[3 * r + c] = J[3 * c + r];
			I[3 * r + c] = s->inertiaLocal[3 * r + c];
		}
	}
	b3DiffMul3( R, g, gl, true );
	if ( b3DiffSolve3( JT, gl, y ) == false )
	{
		return;
	}
	b3DiffMul3( I, y, gl, false );
	b3DiffMul3( R, gl, g, false );
}

static void b3DiffIntegrateRotation( const double q[4], const double w[3], double h, double out[4] )
{
	const double hh = 0.5 * h;
	double r[4] = {
		q[0] + hh * ( w[0] * q[3] + w[1] * q[2] - w[2] * q[1] ),
		q[1] + hh * ( w[1] * q[3] + w[2] * q[0] - w[0] * q[2] ),
		q[2] + hh * ( w[2] * q[3] + w[0] * q[1] - w[1] * q[0] ),
		q[3] - hh * ( w[0] * q[0] + w[1] * q[1] + w[2] * q[2] ),
	};
	double inv = 1.0 / sqrt( r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3] );
	for ( int k = 0; k < 4; ++k )
	{
		out[k] = r[k] * inv;
	}
}

static void b3DiffIntegrateRotationVjp( const double q[4], const double w[3], double h, double gq[4], double gw[3] )
{
	const double hh = 0.5 * h;
	double r[4] = {
		q[0] + hh * ( w[0] * q[3] + w[1] * q[2] - w[2] * q[1] ),
		q[1] + hh * ( w[1] * q[3] + w[2] * q[0] - w[0] * q[2] ),
		q[2] + hh * ( w[2] * q[3] + w[0] * q[1] - w[1] * q[0] ),
		q[3] - hh * ( w[0] * q[0] + w[1] * q[1] + w[2] * q[2] ),
	};
	double inv = 1.0 / sqrt( r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3] );
	double n[4], dot = 0.0;
	for ( int k = 0; k < 4; ++k )
	{
		n[k] = r[k] * inv;
		dot += gq[k] * n[k];
	}
	double g[4];
	for ( int k = 0; k < 4; ++k )
	{
		g[k] = ( gq[k] - n[k] * dot ) * inv;
	}
	gw[0] += hh * ( g[0] * q[3] - g[1] * q[2] + g[2] * q[1] - g[3] * q[0] );
	gw[1] += hh * ( g[0] * q[2] + g[1] * q[3] - g[2] * q[0] - g[3] * q[1] );
	gw[2] += hh * ( -g[0] * q[1] + g[1] * q[0] + g[2] * q[3] - g[3] * q[2] );
	gq[0] = g[0] + hh * ( g[1] * w[2] - g[2] * w[1] - g[3] * w[0] );
	gq[1] = g[1] + hh * ( -g[0] * w[2] + g[2] * w[0] - g[3] * w[1] );
	gq[2] = g[2] + hh * ( g[0] * w[1] - g[1] * w[0] - g[3] * w[2] );
	gq[3] = g[3] + hh * ( g[0] * w[0] + g[1] * w[1] + g[2] * w[2] );
}

static void b3DiffRotateVjp( const double q[4], const float a[3], const double g[3], double gq[4] )
{
	const double u[3] = { q[0], q[1], q[2] }, w = q[3];
	const double A[3] = { a[0], a[1], a[2] };
	double uxa[3] = { u[1] * A[2] - u[2] * A[1], u[2] * A[0] - u[0] * A[2], u[0] * A[1] - u[1] * A[0] };
	double axg[3] = { A[1] * g[2] - A[2] * g[1], A[2] * g[0] - A[0] * g[2], A[0] * g[1] - A[1] * g[0] };
	double gu = g[0] * u[0] + g[1] * u[1] + g[2] * u[2];
	double ua = u[0] * A[0] + u[1] * A[1] + u[2] * A[2];
	double ga = g[0] * A[0] + g[1] * A[1] + g[2] * A[2];
	for ( int k = 0; k < 3; ++k )
	{
		gq[k] += 2.0 * w * axg[k] + 2.0 * ( gu * A[k] + ua * g[k] - 2.0 * ga * u[k] );
	}
	gq[3] += 2.0 * ( g[0] * uxa[0] + g[1] * uxa[1] + g[2] * uxa[2] );
}
