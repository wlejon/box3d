// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

// Reverse pass of the step gradient: differentiates the sub-stepped linear model of a
// captured step described in diff.h.

#include "box3d/diff.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

// Dense LU with partial pivoting, row-major n x n, in place.
static bool b3DiffLuFactor( double* a, int* piv, int n )
{
	for ( int k = 0; k < n; ++k )
	{
		int p = k;
		double best = fabs( a[k * n + k] );
		for ( int i = k + 1; i < n; ++i )
		{
			double v = fabs( a[i * n + k] );
			if ( v > best )
			{
				best = v;
				p = i;
			}
		}
		if ( best < 1e-300 )
		{
			return false;
		}
		piv[k] = p;
		if ( p != k )
		{
			for ( int j = 0; j < n; ++j )
			{
				double t = a[k * n + j];
				a[k * n + j] = a[p * n + j];
				a[p * n + j] = t;
			}
		}
		const double inv = 1.0 / a[k * n + k];
		for ( int i = k + 1; i < n; ++i )
		{
			double f = a[i * n + k] * inv;
			a[i * n + k] = f;
			if ( f != 0.0 )
			{
				for ( int j = k + 1; j < n; ++j )
				{
					a[i * n + j] -= f * a[k * n + j];
				}
			}
		}
	}
	return true;
}

static void b3DiffLuSolve( const double* lu, const int* piv, int n, double* x )
{
	for ( int k = 0; k < n; ++k )
	{
		if ( piv[k] != k )
		{
			double t = x[k];
			x[k] = x[piv[k]];
			x[piv[k]] = t;
		}
	}
	for ( int i = 0; i < n; ++i )
	{
		double s = x[i];
		for ( int j = 0; j < i; ++j )
		{
			s -= lu[i * n + j] * x[j];
		}
		x[i] = s;
	}
	for ( int i = n - 1; i >= 0; --i )
	{
		double s = x[i];
		for ( int j = i + 1; j < n; ++j )
		{
			s -= lu[i * n + j] * x[j];
		}
		x[i] = s / lu[i * n + i];
	}
}

typedef struct b3DiffSystem
{
	int bodyCount;
	int rowCount;
	const b3DiffBodyState* bodies;
	const b3DiffRow* rows;
	double* lu;	  // J M^-1 D^T
	int* piv;
	double* luT;  // its transpose
	int* pivT;
	bool ok;
} b3DiffSystem;

static bool b3DiffMovable( const b3DiffSystem* sys, int b )
{
	return b >= 0 && sys->bodies[b].isDynamic;
}

// out = M^-1 * (lin, ang) for body b
static void b3DiffApplyInvMass( const b3DiffBodyState* s, const double lin[3], const double ang[3], double outLin[3],
								double outAng[3] )
{
	for ( int k = 0; k < 3; ++k )
	{
		outLin[k] = s->invMass * lin[k];
		outAng[k] = s->invIWorld[k * 3 + 0] * ang[0] + s->invIWorld[k * 3 + 1] * ang[1] + s->invIWorld[k * 3 + 2] * ang[2];
	}
}

// Row parts as doubles: which = 0 for J, 1 for D; side 0 = A, 1 = B
static void b3DiffRowPart( const b3DiffRow* r, int which, int side, double lin[3], double ang[3] )
{
	const float* l = which == 0 ? ( side == 0 ? r->linA : r->linB ) : ( side == 0 ? r->coupleLinA : r->coupleLinB );
	const float* a = which == 0 ? ( side == 0 ? r->angA : r->angB ) : ( side == 0 ? r->coupleAngA : r->coupleAngB );
	for ( int k = 0; k < 3; ++k )
	{
		lin[k] = l[k];
		ang[k] = a[k];
	}
}

static int b3DiffRowBody( const b3DiffRow* r, int side )
{
	return side == 0 ? r->bodyA : r->bodyB;
}

// y = R u, where R is J (which = 0) or D (which = 1), optionally scaled by M^-1 first.
static void b3DiffRowsTimes( const b3DiffSystem* sys, int which, bool invMassFirst, const double* u, double* y )
{
	for ( int r = 0; r < sys->rowCount; ++r )
	{
		const b3DiffRow* row = sys->rows + r;
		double s = 0.0;
		for ( int side = 0; side < 2; ++side )
		{
			int b = b3DiffRowBody( row, side );
			if ( b3DiffMovable( sys, b ) == false )
			{
				continue;
			}
			double lin[3], ang[3], vl[3], va[3];
			b3DiffRowPart( row, which, side, lin, ang );
			const double* ub = u + 6 * b;
			if ( invMassFirst )
			{
				b3DiffApplyInvMass( sys->bodies + b, ub, ub + 3, vl, va );
			}
			else
			{
				memcpy( vl, ub, sizeof( vl ) );
				memcpy( va, ub + 3, sizeof( va ) );
			}
			s += lin[0] * vl[0] + lin[1] * vl[1] + lin[2] * vl[2] + ang[0] * va[0] + ang[1] * va[1] + ang[2] * va[2];
		}
		y[r] = s;
	}
}

// u -= (invMass ? M^-1 : I) R^T x
static void b3DiffSubRowsTransposed( const b3DiffSystem* sys, int which, bool invMass, const double* x, double* u )
{
	for ( int r = 0; r < sys->rowCount; ++r )
	{
		const b3DiffRow* row = sys->rows + r;
		for ( int side = 0; side < 2; ++side )
		{
			int b = b3DiffRowBody( row, side );
			if ( b3DiffMovable( sys, b ) == false )
			{
				continue;
			}
			double lin[3], ang[3], dl[3], da[3];
			b3DiffRowPart( row, which, side, lin, ang );
			for ( int k = 0; k < 3; ++k )
			{
				lin[k] *= x[r];
				ang[k] *= x[r];
			}
			if ( invMass )
			{
				b3DiffApplyInvMass( sys->bodies + b, lin, ang, dl, da );
			}
			else
			{
				memcpy( dl, lin, sizeof( dl ) );
				memcpy( da, ang, sizeof( da ) );
			}
			for ( int k = 0; k < 3; ++k )
			{
				u[6 * b + k] -= dl[k];
				u[6 * b + 3 + k] -= da[k];
			}
		}
	}
}

static double b3DiffPairEntry( const b3DiffSystem* sys, const b3DiffRow* jr, const b3DiffRow* dc )
{
	double e = 0.0;
	for ( int sj = 0; sj < 2; ++sj )
	{
		int b = b3DiffRowBody( jr, sj );
		if ( b3DiffMovable( sys, b ) == false )
		{
			continue;
		}
		for ( int sd = 0; sd < 2; ++sd )
		{
			if ( b3DiffRowBody( dc, sd ) != b )
			{
				continue;
			}
			double jl[3], ja[3], dl[3], da[3], ml[3], ma[3];
			b3DiffRowPart( jr, 0, sj, jl, ja );
			b3DiffRowPart( dc, 1, sd, dl, da );
			b3DiffApplyInvMass( sys->bodies + b, dl, da, ml, ma );
			e += jl[0] * ml[0] + jl[1] * ml[1] + jl[2] * ml[2] + ja[0] * ma[0] + ja[1] * ma[1] + ja[2] * ma[2];
		}
	}
	return e;
}

static void b3DiffBuildSystem( b3DiffSystem* sys, const b3DiffStepTrace* trace, float reg )
{
	memset( sys, 0, sizeof( *sys ) );
	sys->bodyCount = trace->bodyCount;
	sys->bodies = trace->bodies;
	sys->rows = trace->rows;
	const int K = trace->rowCount;
	sys->rowCount = K;
	if ( K == 0 )
	{
		sys->ok = true;
		return;
	}
	sys->lu = (double*)calloc( (size_t)K * (size_t)K, sizeof( double ) );
	sys->luT = (double*)calloc( (size_t)K * (size_t)K, sizeof( double ) );
	sys->piv = (int*)calloc( (size_t)K, sizeof( int ) );
	sys->pivT = (int*)calloc( (size_t)K, sizeof( int ) );
	if ( !sys->lu || !sys->luT || !sys->piv || !sys->pivT )
	{
		return;
	}
	double maxDiag = 0.0;
	for ( int r = 0; r < K; ++r )
	{
		for ( int c = 0; c < K; ++c )
		{
			double e = b3DiffPairEntry( sys, trace->rows + r, trace->rows + c );
			sys->lu[r * K + c] = e;
			sys->luT[c * K + r] = e;
		}
		maxDiag = fmax( maxDiag, fabs( sys->lu[r * K + r] ) );
	}
	// Rows on bodies that cannot move have empty rows; the shift keeps the system solvable
	// (their multipliers come out zero) and settles redundant rows, such as four points of
	// one face, without visibly biasing the rest.
	const double shift = ( reg > 0.0f ? (double)reg : 1e-6 ) * ( maxDiag > 0.0 ? maxDiag : 1.0 );
	for ( int r = 0; r < K; ++r )
	{
		sys->lu[r * K + r] += shift;
		sys->luT[r * K + r] += shift;
	}
	sys->ok = b3DiffLuFactor( sys->lu, sys->piv, K ) && b3DiffLuFactor( sys->luT, sys->pivT, K );
}

static void b3DiffFreeSystem( b3DiffSystem* sys )
{
	free( sys->lu );
	free( sys->luT );
	free( sys->piv );
	free( sys->pivT );
}

// u <- P u = u - M^-1 D^T (J M^-1 D^T)^-1 J u
static void b3DiffProject( const b3DiffSystem* sys, double* u, double* scratch )
{
	if ( sys->rowCount == 0 || sys->ok == false )
	{
		return;
	}
	b3DiffRowsTimes( sys, 0, false, u, scratch );
	b3DiffLuSolve( sys->lu, sys->piv, sys->rowCount, scratch );
	b3DiffSubRowsTransposed( sys, 1, true, scratch, u );
}

// g <- P^T g = g - J^T (J M^-1 D^T)^-T D M^-1 g
static void b3DiffProjectTransposed( const b3DiffSystem* sys, double* g, double* scratch )
{
	if ( sys->rowCount == 0 || sys->ok == false )
	{
		return;
	}
	b3DiffRowsTimes( sys, 1, true, g, scratch );
	b3DiffLuSolve( sys->luT, sys->pivT, sys->rowCount, scratch );
	b3DiffSubRowsTransposed( sys, 0, false, scratch, g );
}

// g <- g - J^T S A^-T D M^-1 g, S = diag(massScale): the reverse of the soft solve's
// velocity, which positions integrate before the relax pass.
static void b3DiffSoftProjectTransposed( const b3DiffSystem* sys, double* g, double* scratch )
{
	if ( sys->rowCount == 0 || sys->ok == false )
	{
		return;
	}
	b3DiffRowsTimes( sys, 1, true, g, scratch );
	b3DiffLuSolve( sys->luT, sys->pivT, sys->rowCount, scratch );
	for ( int r = 0; r < sys->rowCount; ++r )
	{
		scratch[r] *= sys->rows[r].massScale;
	}
	b3DiffSubRowsTransposed( sys, 0, false, scratch, g );
}

// Sliding friction's turn: u <- u - M^-1 J^T k J u per damper row, k = c / (1 + c J M^-1 J^T);
// transposed, g <- g - J^T k J M^-1 g. Each damper is one row, so each is a scalar.
static void b3DiffDamp( const b3DiffSystem* sys, const b3DiffStepTrace* trace, double* u, bool transposed )
{
	for ( int d = 0; d < trace->damperCount; ++d )
	{
		b3DiffSystem one = *sys;
		one.rows = trace->dampers + d;
		one.rowCount = 1;
		const b3DiffRow* row = one.rows;
		double c = row->damping, k = b3DiffPairEntry( &one, row, row ), s;
		if ( c <= 0.0 || k <= 0.0 )
		{
			continue;
		}
		double scale = c / ( 1.0 + c * k );
		b3DiffRowsTimes( &one, 0, transposed, u, &s );
		s *= scale;
		b3DiffSubRowsTransposed( &one, 0, transposed == false, &s, u );
	}
}

// Soft position correction, reversed: the step moves x by -M^-1 D^T A^-1 G J dx, so the
// error rows see gC = -G A^-T D M^-1 gDelta, and dx gets J^T gC. Adds into gx (6 per body).
static void b3DiffCorrectionTransposed( const b3DiffSystem* sys, const double* gDelta, double* gx, double* scratch )
{
	if ( sys->rowCount == 0 || sys->ok == false )
	{
		return;
	}
	b3DiffRowsTimes( sys, 1, true, gDelta, scratch );
	b3DiffLuSolve( sys->luT, sys->pivT, sys->rowCount, scratch );
	bool any = false;
	for ( int r = 0; r < sys->rowCount; ++r )
	{
		// b3DiffSubRowsTransposed subtracts, so pass +G y to add -G y.
		scratch[r] *= sys->rows[r].positionRate;
		any = any || scratch[r] != 0.0;
	}
	if ( any )
	{
		b3DiffSubRowsTransposed( sys, 0, false, scratch, gx );
	}
}

// dtheta = 2 vec(dq * conj(q)); adds dL/dq for dL/dtheta = g.
static void b3DiffAngleToQuatVjp( const double q[4], const double g[3], double gq[4] )
{
	const double u[3] = { q[0], q[1], q[2] }, w = q[3];
	// d(theta) = 2 (w dv - dw u + u x dv)  =>  g.dtheta = dv.2(w g + g x u) - dw 2 (u.g)
	double gxu[3] = { g[1] * u[2] - g[2] * u[1], g[2] * u[0] - g[0] * u[2], g[0] * u[1] - g[1] * u[0] };
	for ( int k = 0; k < 3; ++k )
	{
		gq[k] += 2.0 * ( w * g[k] + gxu[k] );
	}
	gq[3] -= 2.0 * ( u[0] * g[0] + u[1] * g[1] + u[2] * g[2] );
}

// Row-major rotation matrix of unit quaternion (x, y, z, w)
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

// Jacobian of I (w2 - w1) + h w2 x I w2 in w2: I + h (skew(w2) I - skew(I w2)), local frame.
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
	// - h skew(I w2)
	J[1] -= h * -Iw[2];
	J[2] -= h * Iw[1];
	J[3] -= h * Iw[2];
	J[5] -= h * -Iw[0];
	J[6] -= h * -Iw[1];
	J[7] -= h * Iw[0];
}

// Box3D's implicit gyroscopic step on world spin w (in place); returns the local w2 used.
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

// Reverse of the gyroscopic step: dw2 = J^-1 I dw1 (local), so g1 = I J^-T g2.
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

// q' = normalize(q + 0.5 * h * (w, 0) * q), quaternions x, y, z, w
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

// Given dL/dq', adds dL/dw into gw and replaces gq with dL/dq.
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

// v' = R(q) a; adds dL/dq for dL/dv' = g (q unit, x y z w)
static void b3DiffRotateVjp( const double q[4], const float a[3], const double g[3], double gq[4] )
{
	const double u[3] = { q[0], q[1], q[2] }, w = q[3];
	const double A[3] = { a[0], a[1], a[2] };
	// v' = a + 2w (u x a) + 2 (u (u.a) - a (u.u))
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

void b3DiffBackwardStep( const b3DiffStepTrace* trace, float reg, b3DiffBodyGrad* grads, float* dForcesOut,
						 float* dTorquesOut )
{
	if ( trace == NULL || grads == NULL || trace->bodyCount <= 0 )
	{
		return;
	}
	const int B = trace->bodyCount;
	const int S = trace->subStepCount > 0 ? trace->subStepCount : 1;
	const double h = (double)trace->dt / (double)S;
	const int N = 6 * B;

	b3DiffSystem sys;
	b3DiffBuildSystem( &sys, trace, reg );

	// Model forward pass, keeping each sub-step's velocities and rotations.
	double* u = (double*)calloc( (size_t)( S + 1 ) * (size_t)N, sizeof( double ) );
	double* q = (double*)calloc( (size_t)( S + 1 ) * (size_t)( 4 * B ), sizeof( double ) );
	double* scratch = (double*)calloc( (size_t)( trace->rowCount > 0 ? trace->rowCount : 1 ), sizeof( double ) );
	double* gu = (double*)calloc( (size_t)N, sizeof( double ) );
	double* gc = (double*)calloc( (size_t)( 3 * B ), sizeof( double ) );
	double* gq = (double*)calloc( (size_t)( 4 * B ), sizeof( double ) );
	double* gDelta = (double*)calloc( (size_t)N, sizeof( double ) );
	double* gx = (double*)calloc( (size_t)N, sizeof( double ) );
	double* gyro = (double*)calloc( (size_t)S * (size_t)( 3 * B ), sizeof( double ) );
	double* gpos = (double*)calloc( (size_t)N, sizeof( double ) );
	if ( !u || !q || !scratch || !gu || !gc || !gq || !gDelta || !gx || !gyro || !gpos )
	{
		goto done;
	}

	for ( int i = 0; i < B; ++i )
	{
		const b3DiffBodyState* s = trace->bodies + i;
		for ( int k = 0; k < 3; ++k )
		{
			u[6 * i + k] = s->linVel0[k];
			u[6 * i + 3 + k] = s->angVel0[k];
		}
		for ( int k = 0; k < 4; ++k )
		{
			q[4 * i + k] = s->quat0[k];
		}
	}
	for ( int st = 0; st < S; ++st )
	{
		double* u0 = u + (size_t)st * N;
		double* u1 = u0 + N;
		memcpy( u1, u0, (size_t)N * sizeof( double ) );
		for ( int i = 0; i < B; ++i )
		{
			const b3DiffBodyState* s = trace->bodies + i;
			if ( s->isDynamic == false )
			{
				continue;
			}
			const double ld = 1.0 / ( 1.0 + h * s->linearDamping );
			const double ad = 1.0 / ( 1.0 + h * s->angularDamping );
			double tau[3] = { s->torque[0], s->torque[1], s->torque[2] }, zero[3] = { 0, 0, 0 }, dummy[3], dw[3];
			b3DiffApplyInvMass( s, zero, tau, dummy, dw );
			for ( int k = 0; k < 3; ++k )
			{
				u1[6 * i + k] = ld * u0[6 * i + k] + h * ( s->invMass * s->force[k] + s->gravityScale * trace->gravity[k] );
				u1[6 * i + 3 + k] = ad * u0[6 * i + 3 + k] + h * dw[k];
			}
			if ( s->gyroscopic )
			{
				double R[9];
				b3DiffQuatMatrix( q + (size_t)st * 4 * B + 4 * i, R );
				b3DiffGyroForward( s, R, h, u1 + 6 * i + 3, gyro + ( (size_t)st * B + i ) * 3 );
			}
		}
		b3DiffDamp( &sys, trace, u1, false );
		b3DiffProject( &sys, u1, scratch );
		for ( int i = 0; i < B; ++i )
		{
			b3DiffIntegrateRotation( q + (size_t)st * 4 * B + 4 * i, u1 + 6 * i + 3, h, q + (size_t)( st + 1 ) * 4 * B + 4 * i );
		}
	}

	// Seed: position output is the origin, p = c - R(q) localCenter.
	for ( int i = 0; i < B; ++i )
	{
		const b3DiffBodyGrad* g = grads + i;
		double gp[3] = { g->dPos[0], g->dPos[1], g->dPos[2] }, mgp[3] = { -gp[0], -gp[1], -gp[2] };
		for ( int k = 0; k < 3; ++k )
		{
			gc[3 * i + k] = gp[k];
			gu[6 * i + k] = g->dLinVel[k];
			gu[6 * i + 3 + k] = g->dAngVel[k];
		}
		for ( int k = 0; k < 4; ++k )
		{
			gq[4 * i + k] = g->dQuat[k];
		}
		b3DiffRotateVjp( q + (size_t)S * 4 * B + 4 * i, trace->bodies[i].localCenter, mgp, gq + 4 * i );
	}

	for ( int st = S - 1; st >= 0; --st )
	{
		const double* u1 = u + (size_t)( st + 1 ) * N;
		for ( int i = 0; i < B; ++i )
		{
			// q_{st+1} = integrate(q_st, w_{st+1} + delta_ang / h)
			// c_{st+1} = c_st + h v_{st+1} + delta_lin, delta = soft correction of (c_st, q_st)
			double gw[3] = { 0.0, 0.0, 0.0 };
			b3DiffIntegrateRotationVjp( q + (size_t)st * 4 * B + 4 * i, u1 + 6 * i + 3, h, gq + 4 * i, gw );
			for ( int k = 0; k < 3; ++k )
			{
				gpos[6 * i + 3 + k] = gw[k];
				gpos[6 * i + k] = h * gc[3 * i + k];
				gDelta[6 * i + k] = gc[3 * i + k];
				gDelta[6 * i + 3 + k] = gw[k] / h;
			}
		}
		memset( gx, 0, (size_t)N * sizeof( double ) );
		b3DiffCorrectionTransposed( &sys, gDelta, gx, scratch );
		for ( int i = 0; i < B; ++i )
		{
			for ( int k = 0; k < 3; ++k )
			{
				gc[3 * i + k] += gx[6 * i + k];
			}
			b3DiffAngleToQuatVjp( q + (size_t)st * 4 * B + 4 * i, gx + 6 * i + 3, gq + 4 * i );
		}
		// Velocity carries on through the relax pass (P); positions moved with the soft
		// solve's velocity.
		b3DiffProjectTransposed( &sys, gu, scratch );
		b3DiffSoftProjectTransposed( &sys, gpos, scratch );
		for ( int k = 0; k < N; ++k )
		{
			gu[k] += gpos[k];
		}
		b3DiffDamp( &sys, trace, gu, true );
		for ( int i = 0; i < B; ++i )
		{
			const b3DiffBodyState* s = trace->bodies + i;
			if ( s->isDynamic == false )
			{
				continue;
			}
			const double ld = 1.0 / ( 1.0 + h * s->linearDamping );
			const double ad = 1.0 / ( 1.0 + h * s->angularDamping );
			double* g = gu + 6 * i;
			if ( s->gyroscopic )
			{
				double R[9];
				b3DiffQuatMatrix( q + (size_t)st * 4 * B + 4 * i, R );
				b3DiffGyroVjp( s, R, gyro + ( (size_t)st * B + i ) * 3, h, g + 3 );
			}
			if ( dForcesOut != NULL )
			{
				for ( int k = 0; k < 3; ++k )
				{
					dForcesOut[3 * i + k] += (float)( h * s->invMass * g[k] );
				}
			}
			if ( dTorquesOut != NULL )
			{
				double zero[3] = { 0, 0, 0 }, dummy[3], it[3];
				b3DiffApplyInvMass( s, zero, g + 3, dummy, it );
				for ( int k = 0; k < 3; ++k )
				{
					dTorquesOut[3 * i + k] += (float)( h * it[k] );
				}
			}
			for ( int k = 0; k < 3; ++k )
			{
				g[k] *= ld;
				g[3 + k] *= ad;
			}
		}
	}

	// c_0 = p_0 + R(q_0) localCenter
	for ( int i = 0; i < B; ++i )
	{
		b3DiffBodyGrad* g = grads + i;
		b3DiffRotateVjp( q + 4 * i, trace->bodies[i].localCenter, gc + 3 * i, gq + 4 * i );
		for ( int k = 0; k < 3; ++k )
		{
			g->dPos[k] = (float)gc[3 * i + k];
			g->dLinVel[k] = (float)gu[6 * i + k];
			g->dAngVel[k] = (float)gu[6 * i + 3 + k];
		}
		for ( int k = 0; k < 4; ++k )
		{
			g->dQuat[k] = (float)gq[4 * i + k];
		}
	}

done:
	free( u );
	free( q );
	free( scratch );
	free( gu );
	free( gc );
	free( gq );
	free( gDelta );
	free( gx );
	free( gyro );
	free( gpos );
	b3DiffFreeSystem( &sys );
}

void b3DiffStepJacobian( const b3DiffStepTrace* trace, float reg,
						 double* AOut, double* BForceOut, double* BTorqueOut )
{
	if ( !trace || trace->bodyCount <= 0 )
	{
		return;
	}
	const int B = trace->bodyCount;
	const int nx = 13 * B;
	const int nu = 3 * B;
	if ( AOut ) memset( AOut, 0, (size_t)nx * (size_t)nx * sizeof( double ) );
	if ( BForceOut ) memset( BForceOut, 0, (size_t)nx * (size_t)nu * sizeof( double ) );
	if ( BTorqueOut ) memset( BTorqueOut, 0, (size_t)nx * (size_t)nu * sizeof( double ) );

	b3DiffBodyGrad* grads = (b3DiffBodyGrad*)calloc( (size_t)B, sizeof( b3DiffBodyGrad ) );
	float* dF = BForceOut ? (float*)calloc( (size_t)nu, sizeof( float ) ) : NULL;
	float* dT = BTorqueOut ? (float*)calloc( (size_t)nu, sizeof( float ) ) : NULL;
	if ( !grads || ( BForceOut && !dF ) || ( BTorqueOut && !dT ) )
	{
		free( grads );
		free( dF );
		free( dT );
		return;
	}

	for ( int row = 0; row < nx; ++row )
	{
		memset( grads, 0, (size_t)B * sizeof( b3DiffBodyGrad ) );
		if ( dF ) memset( dF, 0, (size_t)nu * sizeof( float ) );
		if ( dT ) memset( dT, 0, (size_t)nu * sizeof( float ) );

		const int bi = row / 13;
		const int ci = row % 13;
		if ( ci < 3 ) grads[bi].dPos[ci] = 1.0f;
		else if ( ci < 7 ) grads[bi].dQuat[ci - 3] = 1.0f;
		else if ( ci < 10 ) grads[bi].dLinVel[ci - 7] = 1.0f;
		else grads[bi].dAngVel[ci - 10] = 1.0f;

		b3DiffBackwardStep( trace, reg, grads, dF, dT );

		if ( AOut )
		{
			double* aRow = AOut + (size_t)row * (size_t)nx;
			for ( int j = 0; j < B; ++j )
			{
				const int off = 13 * j;
				for ( int k = 0; k < 3; ++k ) aRow[off + k] = (double)grads[j].dPos[k];
				for ( int k = 0; k < 4; ++k ) aRow[off + 3 + k] = (double)grads[j].dQuat[k];
				for ( int k = 0; k < 3; ++k ) aRow[off + 7 + k] = (double)grads[j].dLinVel[k];
				for ( int k = 0; k < 3; ++k ) aRow[off + 10 + k] = (double)grads[j].dAngVel[k];
			}
		}
		if ( BForceOut )
		{
			double* bfRow = BForceOut + (size_t)row * (size_t)nu;
			for ( int k = 0; k < nu; ++k ) bfRow[k] = (double)dF[k];
		}
		if ( BTorqueOut )
		{
			double* btRow = BTorqueOut + (size_t)row * (size_t)nu;
			for ( int k = 0; k < nu; ++k ) btRow[k] = (double)dT[k];
		}
	}

	free( grads );
	free( dF );
	free( dT );
}
