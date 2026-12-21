// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

// Reverse pass of the step gradient: differentiates Box3D's ordered block Gauss-Seidel
// soft-solve + position-integration + relax sub-step loop (see diff.h).

#include "box3d/diff.h"
#include "diff_math.h"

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

typedef struct b3DiffBlock
{
	int start;
	int count;
	uint8_t flags;
	double* luSolve;
	double* luSolveT;
	int* pivSolve;
	int* pivSolveT;
	bool solveOk;
	double* luRelax;
	double* luRelaxT;
	int* pivRelax;
	int* pivRelaxT;
	bool relaxOk;
} b3DiffBlock;

typedef struct b3DiffSystem
{
	int bodyCount;
	int rowCount;
	const b3DiffBodyState* bodies;
	const b3DiffRow* rows;
	b3DiffBlock* blocks;
	int blockCount;
} b3DiffSystem;

static bool b3DiffMovable( const b3DiffSystem* sys, int b )
{
	return b >= 0 && sys->bodies[b].isDynamic;
}

static void b3DiffApplyInvMass( const b3DiffBodyState* s, const double lin[3], const double ang[3], double outLin[3],
								double outAng[3] )
{
	for ( int k = 0; k < 3; ++k )
	{
		outLin[k] = s->invMass * lin[k];
		outAng[k] = s->invIWorld[k * 3 + 0] * ang[0] + s->invIWorld[k * 3 + 1] * ang[1] + s->invIWorld[k * 3 + 2] * ang[2];
	}
}

// which = 0 for J, 1 for D; side 0 = A, 1 = B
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

static double b3DiffPairEntry( const b3DiffSystem* sys, const b3DiffRow* jr, const b3DiffRow* dc, int colWhich )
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
			b3DiffRowPart( dc, colWhich, sd, dl, da );
			b3DiffApplyInvMass( sys->bodies + b, dl, da, ml, ma );
			e += jl[0] * ml[0] + jl[1] * ml[1] + jl[2] * ml[2] + ja[0] * ma[0] + ja[1] * ma[1] + ja[2] * ma[2];
		}
	}
	return e;
}

// y[0..count-1] = R[start..start+count] * (invMassFirst ? M^-1 : I) * u
static void b3DiffSliceTimes( const b3DiffSystem* sys, const b3DiffRow* rows, int count, int which, bool invMassFirst,
							  const double* u, double* y )
{
	for ( int r = 0; r < count; ++r )
	{
		const b3DiffRow* row = rows + r;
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

// u += sign * (invMass ? M^-1 : I) * R^T * x
static void b3DiffAddSliceTransposed( const b3DiffSystem* sys, const b3DiffRow* rows, int count, int which, bool invMass,
									  double sign, const double* x, double* u )
{
	for ( int r = 0; r < count; ++r )
	{
		const double xr = sign * x[r];
		if ( xr == 0.0 )
		{
			continue;
		}
		const b3DiffRow* row = rows + r;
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
				lin[k] *= xr;
				ang[k] *= xr;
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
				u[6 * b + k] += dl[k];
				u[6 * b + 3 + k] += da[k];
			}
		}
	}
}

static bool b3DiffFactorBlockMatrix( const b3DiffSystem* sys, const b3DiffRow* rows, int K, int colWhich, float reg,
									 double** luOut, double** luTOut, int** pivOut, int** pivTOut )
{
	double* lu = (double*)calloc( (size_t)K * (size_t)K, sizeof( double ) );
	double* luT = (double*)calloc( (size_t)K * (size_t)K, sizeof( double ) );
	int* piv = (int*)calloc( (size_t)K, sizeof( int ) );
	int* pivT = (int*)calloc( (size_t)K, sizeof( int ) );
	if ( !lu || !luT || !piv || !pivT )
	{
		free( lu );
		free( luT );
		free( piv );
		free( pivT );
		return false;
	}
	double maxDiag = 0.0;
	for ( int r = 0; r < K; ++r )
	{
		for ( int c = 0; c < K; ++c )
		{
			double e = b3DiffPairEntry( sys, rows + r, rows + c, colWhich );
			lu[r * K + c] = e;
			luT[c * K + r] = e;
		}
		maxDiag = fmax( maxDiag, fabs( lu[r * K + r] ) );
	}
	const double shift = ( reg > 0.0f ? (double)reg : 1e-6 ) * ( maxDiag > 0.0 ? maxDiag : 1.0 );
	for ( int r = 0; r < K; ++r )
	{
		lu[r * K + r] += shift;
		luT[r * K + r] += shift;
	}
	bool ok = b3DiffLuFactor( lu, piv, K ) && b3DiffLuFactor( luT, pivT, K );
	*luOut = lu;
	*luTOut = luT;
	*pivOut = piv;
	*pivTOut = pivT;
	return ok;
}

static void b3DiffBuildSystem( b3DiffSystem* sys, const b3DiffStepTrace* trace, float reg )
{
	memset( sys, 0, sizeof( *sys ) );
	sys->bodyCount = trace->bodyCount;
	sys->bodies = trace->bodies;
	sys->rows = trace->rows;
	sys->rowCount = trace->rowCount;
	const int K = trace->rowCount;
	if ( K == 0 )
	{
		return;
	}

	// Count contiguous blocks sharing `blockId`.
	int blockCount = 0;
	for ( int r = 0; r < K; )
	{
		int bid = trace->rows[r].blockId;
		int end = r + 1;
		while ( end < K && trace->rows[end].blockId == bid )
		{
			++end;
		}
		++blockCount;
		r = end;
	}

	sys->blocks = (b3DiffBlock*)calloc( (size_t)blockCount, sizeof( b3DiffBlock ) );
	if ( !sys->blocks )
	{
		return;
	}
	sys->blockCount = blockCount;

	int bi = 0;
	for ( int r = 0; r < K; )
	{
		int bid = trace->rows[r].blockId;
		int end = r + 1;
		while ( end < K && trace->rows[end].blockId == bid )
		{
			++end;
		}
		b3DiffBlock* blk = sys->blocks + bi++;
		blk->start = r;
		blk->count = end - r;
		uint8_t flags = trace->rows[r].flags;
		if ( flags == 0 )
		{
			flags = (uint8_t)( b3_diffRowSolve | b3_diffRowRelax | b3_diffRowCoupleInSolve | b3_diffRowWarmStart );
		}
		blk->flags = flags;
		const int solveWhich = ( flags & b3_diffRowCoupleInSolve ) ? 1 : 0;
		if ( flags & b3_diffRowSolve )
		{
			blk->solveOk = b3DiffFactorBlockMatrix( sys, trace->rows + r, blk->count, solveWhich, reg, &blk->luSolve,
													&blk->luSolveT, &blk->pivSolve, &blk->pivSolveT );
		}
		if ( flags & b3_diffRowRelax )
		{
			blk->relaxOk = b3DiffFactorBlockMatrix( sys, trace->rows + r, blk->count, 1, reg, &blk->luRelax, &blk->luRelaxT,
													&blk->pivRelax, &blk->pivRelaxT );
		}
		r = end;
	}
}

static void b3DiffFreeSystem( b3DiffSystem* sys )
{
	for ( int b = 0; b < sys->blockCount; ++b )
	{
		free( sys->blocks[b].luSolve );
		free( sys->blocks[b].luSolveT );
		free( sys->blocks[b].pivSolve );
		free( sys->blocks[b].pivSolveT );
		free( sys->blocks[b].luRelax );
		free( sys->blocks[b].luRelaxT );
		free( sys->blocks[b].pivRelax );
		free( sys->blocks[b].pivRelaxT );
	}
	free( sys->blocks );
}

// Sliding friction's turn: u <- u - M^-1 J^T k J u per damper row, k = c / (1 + c J M^-1 J^T);
// transposed, g <- g - J^T k J M^-1 g.
static void b3DiffDamp( const b3DiffSystem* sys, const b3DiffStepTrace* trace, double* u, bool transposed )
{
	for ( int d = 0; d < trace->damperCount; ++d )
	{
		const b3DiffRow* row = trace->dampers + d;
		double c = row->damping;
		double k = b3DiffPairEntry( sys, row, row, 0 );
		if ( c <= 0.0 || k <= 0.0 )
		{
			continue;
		}
		double scale = c / ( 1.0 + c * k );
		double s = 0.0;
		b3DiffSliceTimes( sys, row, 1, 0, transposed, u, &s );
		s *= scale;
		b3DiffAddSliceTransposed( sys, row, 1, 0, transposed == false, -1.0, &s, u );
	}
}

static double b3DiffRowBiasRate( const b3DiffRow* row, double h )
{
	if ( row->biasRate > 0.0f )
	{
		return (double)row->biasRate;
	}
	if ( row->positionRate > 0.0f && row->massScale > 0.0f && h > 0.0 )
	{
		return (double)row->positionRate / ( h * (double)row->massScale );
	}
	return 0.0;
}

static double b3DiffSlideDotInvMass( const b3DiffSystem* sys, const b3DiffSlideManifold* sm, const double* g )
{
	double s = 0.0;
	for ( int side = 0; side < 2; ++side )
	{
		int b = side == 0 ? sm->bodyA : sm->bodyB;
		if ( b3DiffMovable( sys, b ) == false )
		{
			continue;
		}
		const float* sl = side == 0 ? sm->slipLinA : sm->slipLinB;
		const float* sa = side == 0 ? sm->slipAngA : sm->slipAngB;
		double vl[3], va[3];
		b3DiffApplyInvMass( sys->bodies + b, g + 6 * b, g + 6 * b + 3, vl, va );
		s += sl[0] * vl[0] + sl[1] * vl[1] + sl[2] * vl[2] + sa[0] * va[0] + sa[1] * va[1] + sa[2] * va[2];
	}
	return s;
}

static void b3DiffSlideAddImpulse( const b3DiffSystem* sys, const b3DiffSlideManifold* sm, double impulse, double* u )
{
	if ( impulse == 0.0 )
	{
		return;
	}
	for ( int side = 0; side < 2; ++side )
	{
		int b = side == 0 ? sm->bodyA : sm->bodyB;
		if ( b3DiffMovable( sys, b ) == false )
		{
			continue;
		}
		const float* sl = side == 0 ? sm->slipLinA : sm->slipLinB;
		const float* sa = side == 0 ? sm->slipAngA : sm->slipAngB;
		double lin[3] = { sl[0] * impulse, sl[1] * impulse, sl[2] * impulse };
		double ang[3] = { sa[0] * impulse, sa[1] * impulse, sa[2] * impulse };
		double dl[3], da[3];
		b3DiffApplyInvMass( sys->bodies + b, lin, ang, dl, da );
		for ( int k = 0; k < 3; ++k )
		{
			u[6 * b + k] += dl[k];
			u[6 * b + 3 + k] += da[k];
		}
	}
}

typedef struct b3DiffWarmEntry
{
	uint64_t key;
	double grad;
} b3DiffWarmEntry;

static double b3DiffWarmLookup( const b3DiffWarmEntry* entries, int count, uint64_t key )
{
	if ( key == 0 )
	{
		return 0.0;
	}
	for ( int i = 0; i < count; ++i )
	{
		if ( entries[i].key == key )
		{
			return entries[i].grad;
		}
	}
	return 0.0;
}

static void b3DiffBackwardStepInternal( const b3DiffStepTrace* trace, float reg, b3DiffBodyGrad* grads,
										float* dForcesOut, float* dTorquesOut, bool carryWarmIn,
										const b3DiffWarmEntry* warmAfter, int warmAfterCount,
										b3DiffWarmEntry** warmBeforeOut, int* warmBeforeCountOut )
{
	if ( trace == NULL || grads == NULL || trace->bodyCount <= 0 )
	{
		return;
	}
	const int B = trace->bodyCount;
	const int S = trace->subStepCount > 0 ? trace->subStepCount : 1;
	const double h = (double)trace->dt / (double)S;
	const int N = 6 * B;
	const int K = trace->rowCount;
	const int M = trace->slideCount;

	b3DiffSystem sys;
	b3DiffBuildSystem( &sys, trace, reg );

	const int scratchLen = K > 0 ? K : 1;
	const int slideLen = M > 0 ? M : 1;
	double* u = (double*)calloc( (size_t)N, sizeof( double ) );
	double* uSolve = (double*)calloc( (size_t)S * (size_t)N, sizeof( double ) );
	double* lam = (double*)calloc( (size_t)scratchLen, sizeof( double ) );
	double* lamSlide = (double*)calloc( (size_t)slideLen, sizeof( double ) );
	double* q = (double*)calloc( (size_t)( S + 1 ) * (size_t)( 4 * B ), sizeof( double ) );
	double* gyro = (double*)calloc( (size_t)S * (size_t)( 3 * B ), sizeof( double ) );
	double* gu = (double*)calloc( (size_t)N, sizeof( double ) );
	double* gc = (double*)calloc( (size_t)( 3 * B ), sizeof( double ) );
	double* gq = (double*)calloc( (size_t)( 4 * B ), sizeof( double ) );
	double* gx = (double*)calloc( (size_t)N, sizeof( double ) );
	double* glam = (double*)calloc( (size_t)scratchLen, sizeof( double ) );
	double* glamSlide = (double*)calloc( (size_t)slideLen, sizeof( double ) );
	double* s1 = (double*)calloc( (size_t)scratchLen, sizeof( double ) );
	double* s2 = (double*)calloc( (size_t)scratchLen, sizeof( double ) );
	if ( !u || !uSolve || !lam || !lamSlide || !q || !gyro || !gu || !gc || !gq || !gx || !glam || !glamSlide || !s1 || !s2 )
	{
		goto done;
	}

	// Nominal forward trajectory over S sub-steps (records q, gyro, and soft-solve velocity).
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
				u[6 * i + k] = ld * u[6 * i + k] + h * ( s->invMass * s->force[k] + s->gravityScale * trace->gravity[k] );
				u[6 * i + 3 + k] = ad * u[6 * i + 3 + k] + h * dw[k];
			}
			if ( s->gyroscopic )
			{
				double R[9];
				b3DiffQuatMatrix( q + (size_t)st * 4 * B + 4 * i, R );
				b3DiffGyroForward( s, R, h, u + 6 * i + 3, gyro + ( (size_t)st * B + i ) * 3 );
			}
		}
		b3DiffDamp( &sys, trace, u, false );
		if ( st > 0 )
		{
			for ( int bi = 0; bi < sys.blockCount; ++bi )
			{
				const b3DiffBlock* blk = sys.blocks + bi;
				if ( blk->flags & b3_diffRowWarmStart )
				{
					b3DiffAddSliceTransposed( &sys, trace->rows + blk->start, blk->count, 1, true, 1.0, lam + blk->start, u );
				}
			}
			for ( int si = 0; si < M; ++si )
			{
				b3DiffSlideAddImpulse( &sys, trace->slides + si, lamSlide[si], u );
			}
		}
		for ( int bi = 0; bi < sys.blockCount; ++bi )
		{
			const b3DiffBlock* blk = sys.blocks + bi;
			if ( !( blk->flags & b3_diffRowSolve ) || !blk->solveOk )
			{
				continue;
			}
			const b3DiffRow* rows = trace->rows + blk->start;
			const int colWhich = ( blk->flags & b3_diffRowCoupleInSolve ) ? 1 : 0;
			b3DiffSliceTimes( &sys, rows, blk->count, 0, false, u, s1 );
			b3DiffLuSolve( blk->luSolve, blk->pivSolve, blk->count, s1 );
			for ( int r = 0; r < blk->count; ++r )
			{
				const double ms = (double)rows[r].massScale;
				const double dlam = -ms * s1[r] - ( 1.0 - ms ) * lam[blk->start + r];
				lam[blk->start + r] += dlam;
				s2[r] = dlam;
			}
			b3DiffAddSliceTransposed( &sys, rows, blk->count, colWhich, true, 1.0, s2, u );
		}
		memcpy( uSolve + (size_t)st * N, u, (size_t)N * sizeof( double ) );
		for ( int i = 0; i < B; ++i )
		{
			b3DiffIntegrateRotation( q + (size_t)st * 4 * B + 4 * i, u + 6 * i + 3, h, q + (size_t)( st + 1 ) * 4 * B + 4 * i );
		}
		for ( int bi = 0; bi < sys.blockCount; ++bi )
		{
			const b3DiffBlock* blk = sys.blocks + bi;
			if ( !( blk->flags & b3_diffRowRelax ) || !blk->relaxOk )
			{
				continue;
			}
			const b3DiffRow* rows = trace->rows + blk->start;
			b3DiffSliceTimes( &sys, rows, blk->count, 0, false, u, s1 );
			b3DiffLuSolve( blk->luRelax, blk->pivRelax, blk->count, s1 );
			for ( int r = 0; r < blk->count; ++r )
			{
				const double dlam = -s1[r];
				lam[blk->start + r] += dlam;
				s2[r] = dlam;
			}
			b3DiffAddSliceTransposed( &sys, rows, blk->count, 1, true, 1.0, s2, u );
		}
		for ( int si = 0; si < M; ++si )
		{
			const b3DiffSlideManifold* sm = trace->slides + si;
			double totalN = 0.0;
			for ( int r = sm->normalStart; r < sm->normalStart + sm->normalCount && r < K; ++r )
			{
				totalN += lam[r];
			}
			const double newFric = -(double)sm->mu * totalN;
			const double dFric = newFric - lamSlide[si];
			lamSlide[si] = newFric;
			b3DiffSlideAddImpulse( &sys, sm, dFric, u );
		}
	}

	// Seed output adjoints: p = c - R(q) localCenter.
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

	// Seed warm-start impulse adjoints coming back from the next step in a rollout.
	if ( warmAfter != NULL && warmAfterCount > 0 )
	{
		for ( int r = 0; r < K; ++r )
		{
			glam[r] = b3DiffWarmLookup( warmAfter, warmAfterCount, trace->rows[r].key );
		}
		for ( int si = 0; si < M; ++si )
		{
			glamSlide[si] = b3DiffWarmLookup( warmAfter, warmAfterCount, trace->slides[si].key );
		}
	}

	// Reverse pass over sub-steps S-1 .. 0.
	for ( int st = S - 1; st >= 0; --st )
	{
		// 5b. Reverse Coulomb sliding friction in Relax:
		//     newFric = -mu * sum(lam_n), u' = u + M^-1 J_slip^T (newFric - lamSlide), lamSlide' = newFric.
		for ( int si = M - 1; si >= 0; --si )
		{
			const b3DiffSlideManifold* sm = trace->slides + si;
			const double gUdot = b3DiffSlideDotInvMass( &sys, sm, gu );
			const double gNewFric = glamSlide[si] + gUdot;
			const double dN = -(double)sm->mu * gNewFric;
			for ( int r = sm->normalStart; r < sm->normalStart + sm->normalCount && r < K; ++r )
			{
				glam[r] += dN;
			}
			glamSlide[si] = -gUdot;
		}

		// 5a. Reverse Relax (blocks in reverse order).
		for ( int bi = sys.blockCount - 1; bi >= 0; --bi )
		{
			const b3DiffBlock* blk = sys.blocks + bi;
			if ( !( blk->flags & b3_diffRowRelax ) || !blk->relaxOk )
			{
				continue;
			}
			const b3DiffRow* rows = trace->rows + blk->start;
			b3DiffSliceTimes( &sys, rows, blk->count, 1, true, gu, s1 );
			for ( int r = 0; r < blk->count; ++r )
			{
				s1[r] += glam[blk->start + r];
			}
			b3DiffLuSolve( blk->luRelaxT, blk->pivRelaxT, blk->count, s1 );
			b3DiffAddSliceTransposed( &sys, rows, blk->count, 0, false, -1.0, s1, gu );
		}

		// 4. Reverse IntegratePositions: c_{st+1} = c_st + h v_solve, q_{st+1} = integrate(q_st, w_solve, h).
		const double* us = uSolve + (size_t)st * N;
		for ( int i = 0; i < B; ++i )
		{
			double gw[3] = { 0.0, 0.0, 0.0 };
			b3DiffIntegrateRotationVjp( q + (size_t)st * 4 * B + 4 * i, us + 6 * i + 3, h, gq + 4 * i, gw );
			for ( int k = 0; k < 3; ++k )
			{
				gu[6 * i + k] += h * gc[3 * i + k];
				gu[6 * i + 3 + k] += gw[k];
			}
		}

		// 3. Reverse biased soft Solve (blocks in reverse order, differentiating C(x) bias & impulseScale).
		memset( gx, 0, (size_t)N * sizeof( double ) );
		for ( int bi = sys.blockCount - 1; bi >= 0; --bi )
		{
			const b3DiffBlock* blk = sys.blocks + bi;
			if ( !( blk->flags & b3_diffRowSolve ) || !blk->solveOk )
			{
				continue;
			}
			const b3DiffRow* rows = trace->rows + blk->start;
			const int colWhich = ( blk->flags & b3_diffRowCoupleInSolve ) ? 1 : 0;
			b3DiffSliceTimes( &sys, rows, blk->count, colWhich, true, gu, s1 );
			for ( int r = 0; r < blk->count; ++r )
			{
				const double gdlam = glam[blk->start + r] + s1[r];
				const double ms = (double)rows[r].massScale;
				s2[r] = ms * gdlam;
				glam[blk->start + r] -= ( 1.0 - ms ) * gdlam;
			}
			b3DiffLuSolve( blk->luSolveT, blk->pivSolveT, blk->count, s2 );
			b3DiffAddSliceTransposed( &sys, rows, blk->count, 0, false, -1.0, s2, gu );
			bool hasBias = false;
			for ( int r = 0; r < blk->count; ++r )
			{
				const double br = b3DiffRowBiasRate( rows + r, h );
				s1[r] = br * s2[r];
				if ( s1[r] != 0.0 )
				{
					hasBias = true;
				}
			}
			if ( hasBias )
			{
				b3DiffAddSliceTransposed( &sys, rows, blk->count, 0, false, -1.0, s1, gx );
			}
		}
		for ( int i = 0; i < B; ++i )
		{
			for ( int k = 0; k < 3; ++k )
			{
				gc[3 * i + k] += gx[6 * i + k];
			}
			b3DiffAngleToQuatVjp( q + (size_t)st * 4 * B + 4 * i, gx + 6 * i + 3, gq + 4 * i );
		}

		// 2. Reverse WarmStart (sub-step impulses propagate backward to sub-step st-1, and on st==0 to previous step).
		if ( st > 0 || carryWarmIn )
		{
			for ( int bi = 0; bi < sys.blockCount; ++bi )
			{
				const b3DiffBlock* blk = sys.blocks + bi;
				if ( !( blk->flags & b3_diffRowWarmStart ) )
				{
					continue;
				}
				b3DiffSliceTimes( &sys, trace->rows + blk->start, blk->count, 1, true, gu, s1 );
				for ( int r = 0; r < blk->count; ++r )
				{
					glam[blk->start + r] += s1[r];
				}
			}
			for ( int si = 0; si < M; ++si )
			{
				glamSlide[si] += b3DiffSlideDotInvMass( &sys, trace->slides + si, gu );
			}
		}

		// 1b. Reverse cross-slip damper.
		b3DiffDamp( &sys, trace, gu, true );

		// 1a. Reverse IntegrateVelocities (gyro, forces, torques, damping).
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

	if ( carryWarmIn && warmBeforeOut != NULL && warmBeforeCountOut != NULL )
	{
		const int total = K + M;
		b3DiffWarmEntry* out = total > 0 ? (b3DiffWarmEntry*)calloc( (size_t)total, sizeof( b3DiffWarmEntry ) ) : NULL;
		int n = 0;
		if ( out != NULL )
		{
			for ( int r = 0; r < K; ++r )
			{
				if ( trace->rows[r].key != 0 && glam[r] != 0.0 )
				{
					out[n].key = trace->rows[r].key;
					out[n].grad = glam[r];
					++n;
				}
			}
			for ( int si = 0; si < M; ++si )
			{
				if ( trace->slides[si].key != 0 && glamSlide[si] != 0.0 )
				{
					out[n].key = trace->slides[si].key;
					out[n].grad = glamSlide[si];
					++n;
				}
			}
		}
		*warmBeforeOut = out;
		*warmBeforeCountOut = n;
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
	free( uSolve );
	free( lam );
	free( lamSlide );
	free( q );
	free( gyro );
	free( gu );
	free( gc );
	free( gq );
	free( gx );
	free( glam );
	free( glamSlide );
	free( s1 );
	free( s2 );
	b3DiffFreeSystem( &sys );
}

void b3DiffBackwardStep( const b3DiffStepTrace* trace, float reg, b3DiffBodyGrad* grads, float* dForcesOut,
						 float* dTorquesOut )
{
	b3DiffBackwardStepInternal( trace, reg, grads, dForcesOut, dTorquesOut, false, NULL, 0, NULL, NULL );
}

void b3DiffBackwardRollout( const b3DiffStepTrace* const* traces, int stepCount, float reg,
							b3DiffBodyGrad* gradsInOut, float* dForcesOut, float* dTorquesOut )
{
	if ( traces == NULL || stepCount <= 0 || gradsInOut == NULL )
	{
		return;
	}
	b3DiffWarmEntry* warm = NULL;
	int warmCount = 0;
	for ( int s = stepCount - 1; s >= 0; --s )
	{
		b3DiffWarmEntry* nextWarm = NULL;
		int nextWarmCount = 0;
		const bool carryIn = ( s > 0 );
		b3DiffBackwardStepInternal( traces[s], reg, gradsInOut, dForcesOut, dTorquesOut, carryIn, warm, warmCount,
									carryIn ? &nextWarm : NULL, carryIn ? &nextWarmCount : NULL );
		free( warm );
		warm = nextWarm;
		warmCount = nextWarmCount;
	}
	free( warm );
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
