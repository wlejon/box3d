// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "box3d/diff.h"
#include "box3d/box3d.h"
#include "box3d/math_functions.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static int b3DiffFindBodyIndex( const b3BodyId* bodyIds, int bodyCount, b3BodyId id )
{
	for ( int i = 0; i < bodyCount; ++i )
	{
		if ( bodyIds[i].index1 == id.index1 && bodyIds[i].world0 == id.world0 && bodyIds[i].generation == id.generation )
		{
			return i;
		}
	}
	return -1;
}

static void b3DiffMat3Inv( const b3Matrix3* M, float outInv[9] )
{
	// Columns of M are cx, cy, cz. Build row-major A.
	const double a00 = M->cx.x, a01 = M->cy.x, a02 = M->cz.x;
	const double a10 = M->cx.y, a11 = M->cy.y, a12 = M->cz.y;
	const double a20 = M->cx.z, a21 = M->cy.z, a22 = M->cz.z;

	const double c00 = a11 * a22 - a12 * a21;
	const double c01 = -( a10 * a22 - a12 * a20 );
	const double c02 = a10 * a21 - a11 * a20;
	const double det = a00 * c00 + a01 * c01 + a02 * c02;
	if ( fabs( det ) < 1e-12 )
	{
		memset( outInv, 0, 9 * sizeof( float ) );
		return;
	}
	const double invDet = 1.0 / det;
	outInv[0] = (float)( c00 * invDet );
	outInv[1] = (float)( -( a01 * a22 - a02 * a21 ) * invDet );
	outInv[2] = (float)( ( a01 * a12 - a02 * a11 ) * invDet );
	outInv[3] = (float)( c01 * invDet );
	outInv[4] = (float)( ( a00 * a22 - a02 * a20 ) * invDet );
	outInv[5] = (float)( -( a00 * a12 - a02 * a10 ) * invDet );
	outInv[6] = (float)( c02 * invDet );
	outInv[7] = (float)( -( a00 * a21 - a01 * a20 ) * invDet );
	outInv[8] = (float)( ( a00 * a11 - a01 * a10 ) * invDet );
}

static void b3DiffQuatToMat3( b3Quat q, float R[9] )
{
	const float x = q.v.x, y = q.v.y, z = q.v.z, w = q.s;
	const float xx = x * x, yy = y * y, zz = z * z;
	const float xy = x * y, xz = x * z, yz = y * z;
	const float wx = w * x, wy = w * y, wz = w * z;
	R[0] = 1.0f - 2.0f * ( yy + zz );
	R[1] = 2.0f * ( xy - wz );
	R[2] = 2.0f * ( xz + wy );
	R[3] = 2.0f * ( xy + wz );
	R[4] = 1.0f - 2.0f * ( xx + zz );
	R[5] = 2.0f * ( yz - wx );
	R[6] = 2.0f * ( xz - wy );
	R[7] = 2.0f * ( yz + wx );
	R[8] = 1.0f - 2.0f * ( xx + yy );
}

static void b3DiffComputeWorldInvInertia( b3Quat q, const b3Matrix3* localI, float invIWorld[9] )
{
	float invILocal[9];
	b3DiffMat3Inv( localI, invILocal );
	float R[9];
	b3DiffQuatToMat3( q, R );
	// invIWorld = R * invILocal * R^T
	float tmp[9];
	for ( int r = 0; r < 3; ++r )
	{
		for ( int c = 0; c < 3; ++c )
		{
			tmp[r * 3 + c] = R[r * 3 + 0] * invILocal[0 * 3 + c] + R[r * 3 + 1] * invILocal[1 * 3 + c] +
							 R[r * 3 + 2] * invILocal[2 * 3 + c];
		}
	}
	for ( int r = 0; r < 3; ++r )
	{
		for ( int c = 0; c < 3; ++c )
		{
			invIWorld[r * 3 + c] =
				tmp[r * 3 + 0] * R[c * 3 + 0] + tmp[r * 3 + 1] * R[c * 3 + 1] + tmp[r * 3 + 2] * R[c * 3 + 2];
		}
	}
}

static void b3DiffTangentBasis( const float n[3], float t1[3], float t2[3] )
{
	float ux = 0.0f, uy = 1.0f, uz = 0.0f;
	if ( fabsf( n[1] ) > 0.9f )
	{
		ux = 1.0f;
		uy = 0.0f;
	}
	t1[0] = uy * n[2] - uz * n[1];
	t1[1] = uz * n[0] - ux * n[2];
	t1[2] = ux * n[1] - uy * n[0];
	float len = sqrtf( t1[0] * t1[0] + t1[1] * t1[1] + t1[2] * t1[2] + 1e-12f );
	t1[0] /= len;
	t1[1] /= len;
	t1[2] /= len;
	t2[0] = n[1] * t1[2] - n[2] * t1[1];
	t2[1] = n[2] * t1[0] - n[0] * t1[2];
	t2[2] = n[0] * t1[1] - n[1] * t1[0];
}

static void b3DiffCross3( const float a[3], const float b[3], float out[3] )
{
	out[0] = a[1] * b[2] - a[2] * b[1];
	out[1] = a[2] * b[0] - a[0] * b[2];
	out[2] = a[0] * b[1] - a[1] * b[0];
}

static void b3DiffAppendContact( b3DiffStepTrace* trace, const b3DiffContact* c )
{
	if ( trace->contactCount >= trace->contactCapacity )
	{
		int newCap = trace->contactCapacity > 0 ? trace->contactCapacity * 2 : 32;
		b3DiffContact* buf = (b3DiffContact*)realloc( trace->contacts, (size_t)newCap * sizeof( b3DiffContact ) );
		if ( !buf ) return;
		trace->contacts = buf;
		trace->contactCapacity = newCap;
	}
	trace->contacts[trace->contactCount++] = *c;
}

static void b3DiffAppendJoint( b3DiffStepTrace* trace, const b3DiffJoint* j )
{
	if ( trace->jointCount >= trace->jointCapacity )
	{
		int newCap = trace->jointCapacity > 0 ? trace->jointCapacity * 2 : 16;
		b3DiffJoint* buf = (b3DiffJoint*)realloc( trace->joints, (size_t)newCap * sizeof( b3DiffJoint ) );
		if ( !buf ) return;
		trace->joints = buf;
		trace->jointCapacity = newCap;
	}
	trace->joints[trace->jointCount++] = *j;
}

void b3DiffStepTrace_Init( b3DiffStepTrace* trace )
{
	memset( trace, 0, sizeof( *trace ) );
}

void b3DiffStepTrace_Destroy( b3DiffStepTrace* trace )
{
	if ( !trace ) return;
	free( trace->bodies );
	free( trace->contacts );
	free( trace->joints );
	memset( trace, 0, sizeof( *trace ) );
}

void b3DiffCaptureStep( b3WorldId worldId, const b3BodyId* bodyIds, int bodyCount,
	float dt, int subStepCount, const float* forcesOpt, const float* torquesOpt,
	b3DiffStepTrace* trace )
{
	b3DiffStepTrace_Destroy( trace );
	trace->dt = dt;
	trace->subStepCount = subStepCount > 0 ? subStepCount : 1;
	b3Vec3 grav = b3World_GetGravity( worldId );
	trace->gravity[0] = grav.x;
	trace->gravity[1] = grav.y;
	trace->gravity[2] = grav.z;
	trace->bodyCount = bodyCount;
	if ( bodyCount <= 0 ) return;

	trace->bodies = (b3DiffBodyState*)calloc( (size_t)bodyCount, sizeof( b3DiffBodyState ) );
	for ( int i = 0; i < bodyCount; ++i )
	{
		b3DiffBodyState* bs = &trace->bodies[i];
		bs->bodyId = bodyIds[i];
		bs->isDynamic = ( b3Body_GetType( bodyIds[i] ) == b3_dynamicBody );
		b3WorldTransform xf = b3Body_GetTransform( bodyIds[i] );
		b3Vec3 v = b3Body_GetLinearVelocity( bodyIds[i] );
		b3Vec3 w = b3Body_GetAngularVelocity( bodyIds[i] );
		b3MassData md = b3Body_GetMassData( bodyIds[i] );
		bs->invMass = ( bs->isDynamic && md.mass > 1e-8f ) ? ( 1.0f / md.mass ) : 0.0f;
		if ( bs->isDynamic )
		{
			b3DiffComputeWorldInvInertia( xf.q, &md.inertia, bs->invIWorld );
		}
		bs->linearDamping = b3Body_GetLinearDamping( bodyIds[i] );
		bs->angularDamping = b3Body_GetAngularDamping( bodyIds[i] );
		bs->gravityScale = b3Body_GetGravityScale( bodyIds[i] );
		bs->pos0[0] = (float)xf.p.x;
		bs->pos0[1] = (float)xf.p.y;
		bs->pos0[2] = (float)xf.p.z;
		bs->quat0[0] = xf.q.v.x;
		bs->quat0[1] = xf.q.v.y;
		bs->quat0[2] = xf.q.v.z;
		bs->quat0[3] = xf.q.s;
		bs->linVel0[0] = v.x;
		bs->linVel0[1] = v.y;
		bs->linVel0[2] = v.z;
		bs->angVel0[0] = w.x;
		bs->angVel0[1] = w.y;
		bs->angVel0[2] = w.z;

		if ( bs->isDynamic && forcesOpt )
		{
			b3Vec3 f = { forcesOpt[i * 3 + 0], forcesOpt[i * 3 + 1], forcesOpt[i * 3 + 2] };
			b3Body_ApplyForceToCenter( bodyIds[i], f, true );
		}
		if ( bs->isDynamic && torquesOpt )
		{
			b3Vec3 tau = { torquesOpt[i * 3 + 0], torquesOpt[i * 3 + 1], torquesOpt[i * 3 + 2] };
			b3Body_ApplyTorque( bodyIds[i], tau, true );
		}
	}

	// Execute real Box3D step!
	b3World_Step( worldId, dt, trace->subStepCount );

	// Capture post-step kinematics
	for ( int i = 0; i < bodyCount; ++i )
	{
		b3DiffBodyState* bs = &trace->bodies[i];
		b3WorldTransform xf = b3Body_GetTransform( bodyIds[i] );
		b3Vec3 v = b3Body_GetLinearVelocity( bodyIds[i] );
		b3Vec3 w = b3Body_GetAngularVelocity( bodyIds[i] );
		bs->pos1[0] = (float)xf.p.x;
		bs->pos1[1] = (float)xf.p.y;
		bs->pos1[2] = (float)xf.p.z;
		bs->quat1[0] = xf.q.v.x;
		bs->quat1[1] = xf.q.v.y;
		bs->quat1[2] = xf.q.v.z;
		bs->quat1[3] = xf.q.s;
		bs->linVel1[0] = v.x;
		bs->linVel1[1] = v.y;
		bs->linVel1[2] = v.z;
		bs->angVel1[0] = w.x;
		bs->angVel1[1] = w.y;
		bs->angVel1[2] = w.z;
	}

	// Collect unique active contacts touching traced bodies
	b3ContactId seenContacts[256];
	int seenContactCount = 0;
	b3ContactData cbuf[64];
	for ( int i = 0; i < bodyCount; ++i )
	{
		int n = b3Body_GetContactData( bodyIds[i], cbuf, 64 );
		for ( int ci = 0; ci < n; ++ci )
		{
			bool dup = false;
			for ( int s = 0; s < seenContactCount; ++s )
			{
				if ( seenContacts[s].index1 == cbuf[ci].contactId.index1 &&
					 seenContacts[s].generation == cbuf[ci].contactId.generation )
				{
					dup = true;
					break;
				}
			}
			if ( dup ) continue;
			if ( seenContactCount < 256 ) seenContacts[seenContactCount++] = cbuf[ci].contactId;

			b3BodyId bA = b3Shape_GetBody( cbuf[ci].shapeIdA );
			b3BodyId bB = b3Shape_GetBody( cbuf[ci].shapeIdB );
			int idxA = b3DiffFindBodyIndex( bodyIds, bodyCount, bA );
			int idxB = b3DiffFindBodyIndex( bodyIds, bodyCount, bB );
			if ( idxA < 0 && idxB < 0 ) continue;
			float mu = sqrtf( b3Shape_GetFriction( cbuf[ci].shapeIdA ) * b3Shape_GetFriction( cbuf[ci].shapeIdB ) );
			float rest = fmaxf( b3Shape_GetRestitution( cbuf[ci].shapeIdA ), b3Shape_GetRestitution( cbuf[ci].shapeIdB ) );

			for ( int mi = 0; mi < cbuf[ci].manifoldCount; ++mi )
			{
				const b3Manifold* m = &cbuf[ci].manifolds[mi];
				float nrm[3] = { m->normal.x, m->normal.y, m->normal.z };
				float t1[3], t2[3];
				b3DiffTangentBasis( nrm, t1, t2 );
				float f1 = m->frictionImpulse.x * t1[0] + m->frictionImpulse.y * t1[1] + m->frictionImpulse.z * t1[2];
				float f2 = m->frictionImpulse.x * t2[0] + m->frictionImpulse.y * t2[1] + m->frictionImpulse.z * t2[2];
				for ( int pi = 0; pi < m->pointCount; ++pi )
				{
					const b3ManifoldPoint* mp = &m->points[pi];
					if ( mp->totalNormalImpulse <= 1e-7f && mp->separation > 1e-4f ) continue;
					b3DiffContact dc;
					memset( &dc, 0, sizeof( dc ) );
					dc.bodyA = idxA;
					dc.bodyB = idxB;
					dc.rA[0] = mp->anchorA.x; dc.rA[1] = mp->anchorA.y; dc.rA[2] = mp->anchorA.z;
					dc.rB[0] = mp->anchorB.x; dc.rB[1] = mp->anchorB.y; dc.rB[2] = mp->anchorB.z;
					memcpy( dc.normal, nrm, sizeof( nrm ) );
					memcpy( dc.tangent1, t1, sizeof( t1 ) );
					memcpy( dc.tangent2, t2, sizeof( t2 ) );
					dc.normalImpulse = mp->totalNormalImpulse;
					dc.frictionImpulse1 = f1 / (float)( m->pointCount > 0 ? m->pointCount : 1 );
					dc.frictionImpulse2 = f2 / (float)( m->pointCount > 0 ? m->pointCount : 1 );
					dc.friction = mu;
					dc.restitution = rest;
					dc.separation = mp->separation;
					b3DiffAppendContact( trace, &dc );
				}
			}
		}
	}

	// Collect unique active bilateral joints touching traced bodies
	b3JointId seenJoints[128];
	int seenJointCount = 0;
	b3JointId jbuf[32];
	for ( int i = 0; i < bodyCount; ++i )
	{
		int nj = b3Body_GetJoints( bodyIds[i], jbuf, 32 );
		for ( int ji = 0; ji < nj; ++ji )
		{
			bool dup = false;
			for ( int s = 0; s < seenJointCount; ++s )
			{
				if ( seenJoints[s].index1 == jbuf[ji].index1 && seenJoints[s].generation == jbuf[ji].generation )
				{
					dup = true;
					break;
				}
			}
			if ( dup ) continue;
			if ( seenJointCount < 128 ) seenJoints[seenJointCount++] = jbuf[ji];

			b3JointType jtype = b3Joint_GetType( jbuf[ji] );
			if ( jtype == b3_filterJoint ) continue;
			b3BodyId bA = b3Joint_GetBodyA( jbuf[ji] );
			b3BodyId bB = b3Joint_GetBodyB( jbuf[ji] );
			int idxA = b3DiffFindBodyIndex( bodyIds, bodyCount, bA );
			int idxB = b3DiffFindBodyIndex( bodyIds, bodyCount, bB );
			if ( idxA < 0 && idxB < 0 ) continue;

			b3WorldTransform xfA = b3Body_GetTransform( bA );
			b3WorldTransform xfB = b3Body_GetTransform( bB );
			b3Transform lfA = b3Joint_GetLocalFrameA( jbuf[ji] );
			b3Transform lfB = b3Joint_GetLocalFrameB( jbuf[ji] );
			b3Vec3 rA = b3RotateVector( xfA.q, lfA.p );
			b3Vec3 rB = b3RotateVector( xfB.q, lfB.p );
			b3Vec3 ax = b3RotateVector( xfA.q, b3RotateVector( lfA.q, (b3Vec3){ 1.0f, 0.0f, 0.0f } ) );

			b3DiffJoint dj;
			memset( &dj, 0, sizeof( dj ) );
			dj.bodyA = idxA;
			dj.bodyB = idxB;
			dj.type = jtype;
			dj.rA[0] = rA.x; dj.rA[1] = rA.y; dj.rA[2] = rA.z;
			dj.rB[0] = rB.x; dj.rB[1] = rB.y; dj.rB[2] = rB.z;
			dj.axis[0] = ax.x; dj.axis[1] = ax.y; dj.axis[2] = ax.z;
			b3DiffAppendJoint( trace, &dj );
		}
	}
}

// Dense SPD Cholesky solve A * x = b (row-major K x K double matrix)
static bool b3DiffCholeskySolve( const double* A, const double* b, int K, double* x )
{
	double* L = (double*)calloc( (size_t)K * (size_t)K, sizeof( double ) );
	double* y = (double*)calloc( (size_t)K, sizeof( double ) );
	if ( !L || !y )
	{
		free( L );
		free( y );
		return false;
	}
	for ( int i = 0; i < K; ++i )
	{
		for ( int j = 0; j <= i; ++j )
		{
			double sum = A[i * K + j];
			for ( int k = 0; k < j; ++k ) sum -= L[i * K + k] * L[j * K + k];
			if ( i == j )
			{
				if ( sum <= 1e-14 ) sum = 1e-14;
				L[i * K + j] = sqrt( sum );
			}
			else
			{
				L[i * K + j] = sum / L[j * K + j];
			}
		}
	}
	for ( int i = 0; i < K; ++i )
	{
		double sum = b[i];
		for ( int k = 0; k < i; ++k ) sum -= L[i * K + k] * y[k];
		y[i] = sum / L[i * K + i];
	}
	for ( int i = K - 1; i >= 0; --i )
	{
		double sum = y[i];
		for ( int k = i + 1; k < K; ++k ) sum -= L[k * K + i] * x[k];
		x[i] = sum / L[i * K + i];
	}
	free( L );
	free( y );
	return true;
}

typedef struct b3DiffJRow
{
	int bodyA, bodyB;
	double linA[3], angA[3];
	double linB[3], angB[3];
} b3DiffJRow;

static void b3DiffPushRow( b3DiffJRow** rows, int* count, int* cap, b3DiffJRow r )
{
	if ( *count >= *cap )
	{
		int nc = *cap > 0 ? ( *cap * 2 ) : 32;
		b3DiffJRow* nb = (b3DiffJRow*)realloc( *rows, (size_t)nc * sizeof( b3DiffJRow ) );
		if ( !nb ) return;
		*rows = nb;
		*cap = nc;
	}
	( *rows )[( *count )++] = r;
}

static void b3DiffAddPointRow( b3DiffJRow** rows, int* count, int* cap, int bA, int bB,
	const float rA[3], const float rB[3], const float dir[3] )
{
	b3DiffJRow row;
	memset( &row, 0, sizeof( row ) );
	row.bodyA = bA;
	row.bodyB = bB;
	float rAxD[3], rBxD[3];
	b3DiffCross3( rA, dir, rAxD );
	b3DiffCross3( rB, dir, rBxD );
	for ( int k = 0; k < 3; ++k )
	{
		row.linA[k] = -dir[k];
		row.angA[k] = -rAxD[k];
		row.linB[k] = dir[k];
		row.angB[k] = rBxD[k];
	}
	b3DiffPushRow( rows, count, cap, row );
}

static void b3DiffAddAngRow( b3DiffJRow** rows, int* count, int* cap, int bA, int bB, const float dir[3] )
{
	b3DiffJRow row;
	memset( &row, 0, sizeof( row ) );
	row.bodyA = bA;
	row.bodyB = bB;
	for ( int k = 0; k < 3; ++k )
	{
		row.angA[k] = -dir[k];
		row.angB[k] = dir[k];
	}
	b3DiffPushRow( rows, count, cap, row );
}

void b3DiffBackwardStep( const b3DiffStepTrace* trace, float reg,
	b3DiffBodyGrad* gradsInOut, float* dForcesOut, float* dTorquesOut )
{
	if ( !trace || trace->bodyCount <= 0 || !gradsInOut ) return;
	const int B = trace->bodyCount;
	const double dt = (double)trace->dt;
	const int S = trace->subStepCount > 0 ? trace->subStepCount : 1;
	const double h = dt / (double)S;

	// Generalized velocity adjoints g_v[6*B] = [dv_0, dw_0, dv_1, dw_1, ...]
	double* gv = (double*)calloc( (size_t)( 6 * B ), sizeof( double ) );
	if ( !gv ) return;

	// 1. Exact semi-implicit Euler pose integration VJP:
	//    p1 = p0 + dt * v1  => gv += dt * dPos1, dPos0 = dPos1
	//    q1 = norm(q0 + 0.5*dt*Omega(w1)*q0) => exact dQuat0, dw1
	for ( int i = 0; i < B; ++i )
	{
		const b3DiffBodyState* bs = &trace->bodies[i];
		b3DiffBodyGrad* g = &gradsInOut[i];
		for ( int k = 0; k < 3; ++k )
		{
			gv[i * 6 + k] = (double)g->dLinVel[k] + dt * (double)g->dPos[k];
			gv[i * 6 + 3 + k] = (double)g->dAngVel[k];
		}

		// Quaternion integration VJP: qRaw = q0 + 0.5*dt*(w_quat * q0)
		// (w_quat * q0) = [ wy*qz - wz*qy + wx*qw, wz*qx - wx*qz + wy*qw, wx*qy - wy*qx + wz*qw, -(wx*qx+wy*qy+wz*qz) ]
		const double qx = bs->quat0[0], qy = bs->quat0[1], qz = bs->quat0[2], qw = bs->quat0[3];
		const double wx = bs->angVel1[0], wy = bs->angVel1[1], wz = bs->angVel1[2];
		const double halfDt = 0.5 * dt;
		double qr[4] = {
			qx + halfDt * ( wy * qz - wz * qy + wx * qw ),
			qy + halfDt * ( wz * qx - wx * qz + wy * qw ),
			qz + halfDt * ( wx * qy - wy * qx + wz * qw ),
			qw + halfDt * ( -( wx * qx + wy * qy + wz * qz ) ),
		};
		double invQ = 1.0 / sqrt( qr[0] * qr[0] + qr[1] * qr[1] + qr[2] * qr[2] + qr[3] * qr[3] + 1e-12 );
		double qn[4] = { qr[0] * invQ, qr[1] * invQ, qr[2] * invQ, qr[3] * invQ };
		double dqDot = g->dQuat[0] * qn[0] + g->dQuat[1] * qn[1] + g->dQuat[2] * qn[2] + g->dQuat[3] * qn[3];
		double dqr[4];
		for ( int k = 0; k < 4; ++k ) dqr[k] = ( (double)g->dQuat[k] - qn[k] * dqDot ) * invQ;

		gv[i * 6 + 3] += halfDt * ( dqr[0] * qw - dqr[1] * qz + dqr[2] * qy - dqr[3] * qx );
		gv[i * 6 + 4] += halfDt * ( dqr[0] * qz + dqr[1] * qw - dqr[2] * qx - dqr[3] * qy );
		gv[i * 6 + 5] += halfDt * ( -dqr[0] * qy + dqr[1] * qx + dqr[2] * qw - dqr[3] * qz );

		double dq0[4] = {
			dqr[0] + halfDt * ( dqr[1] * wz - dqr[2] * wy - dqr[3] * wx ),
			dqr[1] + halfDt * ( -dqr[0] * wz + dqr[2] * wx - dqr[3] * wy ),
			dqr[2] + halfDt * ( dqr[0] * wy - dqr[1] * wx - dqr[3] * wz ),
			dqr[3] + halfDt * ( dqr[0] * wx + dqr[1] * wy + dqr[2] * wz ),
		};
		for ( int k = 0; k < 4; ++k ) g->dQuat[k] = (float)dq0[k];
	}

	// 2. Assemble Active-Set KKT/LCP Constraint Jacobian J from active contacts & bilateral joints
	b3DiffJRow* rows = NULL;
	int K = 0, cap = 0;
	for ( int ci = 0; ci < trace->contactCount; ++ci )
	{
		const b3DiffContact* c = &trace->contacts[ci];
		b3DiffAddPointRow( &rows, &K, &cap, c->bodyA, c->bodyB, c->rA, c->rB, c->normal );
		// Sticking friction rows active when |lambda_t| < 0.99 * mu * lambda_n
		const float fMag = sqrtf( c->frictionImpulse1 * c->frictionImpulse1 + c->frictionImpulse2 * c->frictionImpulse2 );
		if ( c->friction > 1e-4f && c->normalImpulse > 1e-6f && fMag < 0.99f * c->friction * c->normalImpulse )
		{
			b3DiffAddPointRow( &rows, &K, &cap, c->bodyA, c->bodyB, c->rA, c->rB, c->tangent1 );
			b3DiffAddPointRow( &rows, &K, &cap, c->bodyA, c->bodyB, c->rA, c->rB, c->tangent2 );
		}
	}
	for ( int ji = 0; ji < trace->jointCount; ++ji )
	{
		const b3DiffJoint* j = &trace->joints[ji];
		const float ex[3] = { 1, 0, 0 }, ey[3] = { 0, 1, 0 }, ez[3] = { 0, 0, 1 };
		if ( j->type == b3_distanceJoint )
		{
			// 1D distance constraint along anchor-to-anchor direction
			float pA[3] = { 0, 0, 0 }, pB[3] = { 0, 0, 0 };
			if ( j->bodyA >= 0 )
			{
				for ( int k = 0; k < 3; ++k ) pA[k] = trace->bodies[j->bodyA].pos1[k] + j->rA[k];
			}
			if ( j->bodyB >= 0 )
			{
				for ( int k = 0; k < 3; ++k ) pB[k] = trace->bodies[j->bodyB].pos1[k] + j->rB[k];
			}
			float d[3] = { pB[0] - pA[0], pB[1] - pA[1], pB[2] - pA[2] };
			float len = sqrtf( d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + 1e-10f );
			d[0] /= len; d[1] /= len; d[2] /= len;
			b3DiffAddPointRow( &rows, &K, &cap, j->bodyA, j->bodyB, j->rA, j->rB, d );
		}
		else if ( j->type == b3_sphericalJoint )
		{
			b3DiffAddPointRow( &rows, &K, &cap, j->bodyA, j->bodyB, j->rA, j->rB, ex );
			b3DiffAddPointRow( &rows, &K, &cap, j->bodyA, j->bodyB, j->rA, j->rB, ey );
			b3DiffAddPointRow( &rows, &K, &cap, j->bodyA, j->bodyB, j->rA, j->rB, ez );
		}
		else if ( j->type == b3_revoluteJoint )
		{
			b3DiffAddPointRow( &rows, &K, &cap, j->bodyA, j->bodyB, j->rA, j->rB, ex );
			b3DiffAddPointRow( &rows, &K, &cap, j->bodyA, j->bodyB, j->rA, j->rB, ey );
			b3DiffAddPointRow( &rows, &K, &cap, j->bodyA, j->bodyB, j->rA, j->rB, ez );
			float t1[3], t2[3];
			b3DiffTangentBasis( j->axis, t1, t2 );
			b3DiffAddAngRow( &rows, &K, &cap, j->bodyA, j->bodyB, t1 );
			b3DiffAddAngRow( &rows, &K, &cap, j->bodyA, j->bodyB, t2 );
		}
		else if ( j->type == b3_weldJoint )
		{
			b3DiffAddPointRow( &rows, &K, &cap, j->bodyA, j->bodyB, j->rA, j->rB, ex );
			b3DiffAddPointRow( &rows, &K, &cap, j->bodyA, j->bodyB, j->rA, j->rB, ey );
			b3DiffAddPointRow( &rows, &K, &cap, j->bodyA, j->bodyB, j->rA, j->rB, ez );
			b3DiffAddAngRow( &rows, &K, &cap, j->bodyA, j->bodyB, ex );
			b3DiffAddAngRow( &rows, &K, &cap, j->bodyA, j->bodyB, ey );
			b3DiffAddAngRow( &rows, &K, &cap, j->bodyA, j->bodyB, ez );
		}
		else if ( j->type == b3_prismaticJoint )
		{
			float t1[3], t2[3];
			b3DiffTangentBasis( j->axis, t1, t2 );
			b3DiffAddPointRow( &rows, &K, &cap, j->bodyA, j->bodyB, j->rA, j->rB, t1 );
			b3DiffAddPointRow( &rows, &K, &cap, j->bodyA, j->bodyB, j->rA, j->rB, t2 );
			b3DiffAddAngRow( &rows, &K, &cap, j->bodyA, j->bodyB, ex );
			b3DiffAddAngRow( &rows, &K, &cap, j->bodyA, j->bodyB, ey );
			b3DiffAddAngRow( &rows, &K, &cap, j->bodyA, j->bodyB, ez );
		}
	}

	// 3. Solve regularized SPD KKT adjoint: (J M^{-1} J^T + reg*I) mu = J M^{-1} gv, gv_free = gv - J^T mu
	if ( K > 0 )
	{
		// Compute M^{-1} * gv
		double* MinvGv = (double*)calloc( (size_t)( 6 * B ), sizeof( double ) );
		double* A = (double*)calloc( (size_t)K * (size_t)K, sizeof( double ) );
		double* rhs = (double*)calloc( (size_t)K, sizeof( double ) );
		double* mu = (double*)calloc( (size_t)K, sizeof( double ) );
		if ( MinvGv && A && rhs && mu )
		{
			for ( int i = 0; i < B; ++i )
			{
				const b3DiffBodyState* bs = &trace->bodies[i];
				if ( !bs->isDynamic ) continue;
				for ( int k = 0; k < 3; ++k ) MinvGv[i * 6 + k] = (double)bs->invMass * gv[i * 6 + k];
				for ( int r = 0; r < 3; ++r )
				{
					double s = 0.0;
					for ( int c = 0; c < 3; ++c ) s += (double)bs->invIWorld[r * 3 + c] * gv[i * 6 + 3 + c];
					MinvGv[i * 6 + 3 + r] = s;
				}
			}
			for ( int r = 0; r < K; ++r )
			{
				const b3DiffJRow* jr = &rows[r];
				double val = 0.0;
				if ( jr->bodyA >= 0 )
				{
					for ( int k = 0; k < 3; ++k )
					{
						val += jr->linA[k] * MinvGv[jr->bodyA * 6 + k] + jr->angA[k] * MinvGv[jr->bodyA * 6 + 3 + k];
					}
				}
				if ( jr->bodyB >= 0 )
				{
					for ( int k = 0; k < 3; ++k )
					{
						val += jr->linB[k] * MinvGv[jr->bodyB * 6 + k] + jr->angB[k] * MinvGv[jr->bodyB * 6 + 3 + k];
					}
				}
				rhs[r] = val;

				for ( int c = 0; c <= r; ++c )
				{
					const b3DiffJRow* jc = &rows[c];
					double entry = 0.0;
					// Accumulate body contributions shared by rows r and c
					const int bodies[2] = { jr->bodyA, jr->bodyB };
					for ( int bi = 0; bi < 2; ++bi )
					{
						int b = bodies[bi];
						if ( b < 0 || !trace->bodies[b].isDynamic ) continue;
						const double* rLin = ( bi == 0 ) ? jr->linA : jr->linB;
						const double* rAng = ( bi == 0 ) ? jr->angA : jr->angB;
						const double* cLin = NULL;
						const double* cAng = NULL;
						if ( jc->bodyA == b ) { cLin = jc->linA; cAng = jc->angA; }
						else if ( jc->bodyB == b ) { cLin = jc->linB; cAng = jc->angB; }
						if ( !cLin ) continue;
						const b3DiffBodyState* bs = &trace->bodies[b];
						entry += (double)bs->invMass * ( rLin[0] * cLin[0] + rLin[1] * cLin[1] + rLin[2] * cLin[2] );
						for ( int m = 0; m < 3; ++m )
						{
							for ( int n = 0; n < 3; ++n )
							{
								entry += rAng[m] * (double)bs->invIWorld[m * 3 + n] * cAng[n];
							}
						}
					}
					if ( r == c ) entry += (double)( reg > 1e-9f ? reg : 1e-4f );
					A[r * K + c] = entry;
					A[c * K + r] = entry;
				}
			}

			if ( b3DiffCholeskySolve( A, rhs, K, mu ) )
			{
				for ( int r = 0; r < K; ++r )
				{
					const b3DiffJRow* jr = &rows[r];
					if ( jr->bodyA >= 0 )
					{
						for ( int k = 0; k < 3; ++k )
						{
							gv[jr->bodyA * 6 + k] -= jr->linA[k] * mu[r];
							gv[jr->bodyA * 6 + 3 + k] -= jr->angA[k] * mu[r];
						}
					}
					if ( jr->bodyB >= 0 )
					{
						for ( int k = 0; k < 3; ++k )
						{
							gv[jr->bodyB * 6 + k] -= jr->linB[k] * mu[r];
							gv[jr->bodyB * 6 + 3 + k] -= jr->angB[k] * mu[r];
						}
					}
				}
			}
		}
		free( MinvGv );
		free( A );
		free( rhs );
		free( mu );
	}
	free( rows );

	// 4. Free-velocity integration VJP (exact Box3D substep Pade damping!)
	//    Each substep: v_{s+1} = damp * v_s + h * invM * f + h * gScale * g
	//    Over S substeps: v_S = damp^S * v_0 + (h * sum_{k=0}^{S-1} damp^k) * invM * f
	for ( int i = 0; i < B; ++i )
	{
		const b3DiffBodyState* bs = &trace->bodies[i];
		b3DiffBodyGrad* g = &gradsInOut[i];
		if ( !bs->isDynamic )
		{
			g->dLinVel[0] = g->dLinVel[1] = g->dLinVel[2] = 0.0f;
			g->dAngVel[0] = g->dAngVel[1] = g->dAngVel[2] = 0.0f;
			continue;
		}
		const double lDamp = 1.0 / ( 1.0 + h * (double)bs->linearDamping );
		const double aDamp = 1.0 / ( 1.0 + h * (double)bs->angularDamping );
		double lPow = 1.0, lSum = 0.0, aPow = 1.0, aSum = 0.0;
		for ( int s = 0; s < S; ++s )
		{
			lSum += lPow;
			lPow *= lDamp;
			aSum += aPow;
			aPow *= aDamp;
		}
		const double fScale = h * lSum * (double)bs->invMass;
		const double tScale = h * aSum;

		for ( int k = 0; k < 3; ++k )
		{
			g->dLinVel[k] = (float)( lPow * gv[i * 6 + k] );
			g->dAngVel[k] = (float)( aPow * gv[i * 6 + 3 + k] );
			if ( dForcesOut ) dForcesOut[i * 3 + k] += (float)( fScale * gv[i * 6 + k] );
		}
		if ( dTorquesOut )
		{
			for ( int r = 0; r < 3; ++r )
			{
				double s = 0.0;
				for ( int c = 0; c < 3; ++c ) s += (double)bs->invIWorld[r * 3 + c] * gv[i * 6 + 3 + c];
				dTorquesOut[i * 3 + r] += (float)( tScale * s );
			}
		}
	}
	free( gv );
}
