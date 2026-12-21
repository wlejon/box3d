// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

// Capture side of the step gradient: runs the real step and records the bodies and the
// constraint rows that acted (see diff.h). The reverse pass is in diff_backward.c.

#include "body.h"
#include "physics_world.h"

#include "box3d/box3d.h"
#include "box3d/diff.h"
#include "box3d/math_functions.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static int b3DiffFindBody( const b3BodyId* ids, int count, b3BodyId id )
{
	for ( int i = 0; i < count; ++i )
	{
		if ( ids[i].index1 == id.index1 && ids[i].world0 == id.world0 && ids[i].generation == id.generation )
		{
			return i;
		}
	}
	return -1;
}

static void b3DiffInverse3( const b3Matrix3* m, float out[9] )
{
	// Columns of m are cx, cy, cz; out is row-major.
	const double a00 = m->cx.x, a01 = m->cy.x, a02 = m->cz.x;
	const double a10 = m->cx.y, a11 = m->cy.y, a12 = m->cz.y;
	const double a20 = m->cx.z, a21 = m->cy.z, a22 = m->cz.z;
	const double c00 = a11 * a22 - a12 * a21;
	const double c01 = -( a10 * a22 - a12 * a20 );
	const double c02 = a10 * a21 - a11 * a20;
	const double det = a00 * c00 + a01 * c01 + a02 * c02;
	if ( fabs( det ) < 1e-20 )
	{
		memset( out, 0, 9 * sizeof( float ) );
		return;
	}
	const double s = 1.0 / det;
	out[0] = (float)( c00 * s );
	out[1] = (float)( -( a01 * a22 - a02 * a21 ) * s );
	out[2] = (float)( ( a01 * a12 - a02 * a11 ) * s );
	out[3] = (float)( c01 * s );
	out[4] = (float)( ( a00 * a22 - a02 * a20 ) * s );
	out[5] = (float)( -( a00 * a12 - a02 * a10 ) * s );
	out[6] = (float)( c02 * s );
	out[7] = (float)( -( a00 * a21 - a01 * a20 ) * s );
	out[8] = (float)( ( a00 * a11 - a01 * a10 ) * s );
}

static void b3DiffWorldInvInertia( b3Quat q, const b3Matrix3* localInertia, float out[9] )
{
	float inv[9];
	b3DiffInverse3( localInertia, inv );
	b3Matrix3 r = b3MakeMatrixFromQuat( q );
	const float R[9] = { r.cx.x, r.cy.x, r.cz.x, r.cx.y, r.cy.y, r.cz.y, r.cx.z, r.cy.z, r.cz.z };
	float t[9];
	for ( int i = 0; i < 3; ++i )
	{
		for ( int j = 0; j < 3; ++j )
		{
			t[i * 3 + j] = R[i * 3 + 0] * inv[0 * 3 + j] + R[i * 3 + 1] * inv[1 * 3 + j] + R[i * 3 + 2] * inv[2 * 3 + j];
		}
	}
	for ( int i = 0; i < 3; ++i )
	{
		for ( int j = 0; j < 3; ++j )
		{
			out[i * 3 + j] = t[i * 3 + 0] * R[j * 3 + 0] + t[i * 3 + 1] * R[j * 3 + 1] + t[i * 3 + 2] * R[j * 3 + 2];
		}
	}
}

static void b3DiffPerpBasis( b3Vec3 n, b3Vec3* t1, b3Vec3* t2 )
{
	b3Vec3 u = fabsf( n.y ) > 0.9f ? (b3Vec3){ 1.0f, 0.0f, 0.0f } : (b3Vec3){ 0.0f, 1.0f, 0.0f };
	*t1 = b3Normalize( b3Cross( u, n ) );
	*t2 = b3Cross( n, *t1 );
}

static void b3DiffSet3( float out[3], b3Vec3 v )
{
	out[0] = v.x;
	out[1] = v.y;
	out[2] = v.z;
}

static b3DiffRow* b3DiffPushRow( b3DiffStepTrace* trace )
{
	if ( trace->rowCount == trace->rowCapacity )
	{
		int cap = trace->rowCapacity > 0 ? 2 * trace->rowCapacity : 32;
		b3DiffRow* rows = (b3DiffRow*)realloc( trace->rows, (size_t)cap * sizeof( b3DiffRow ) );
		if ( rows == NULL )
		{
			return NULL;
		}
		trace->rows = rows;
		trace->rowCapacity = cap;
	}
	b3DiffRow* row = trace->rows + trace->rowCount++;
	memset( row, 0, sizeof( *row ) );
	row->massScale = 1.0f;
	return row;
}

static void b3DiffCopyCouple( b3DiffRow* row )
{
	memcpy( row->coupleLinA, row->linA, sizeof( row->linA ) );
	memcpy( row->coupleAngA, row->angA, sizeof( row->angA ) );
	memcpy( row->coupleLinB, row->linB, sizeof( row->linB ) );
	memcpy( row->coupleAngB, row->angB, sizeof( row->angB ) );
}

// Row for the relative velocity of two points along d: (vB + wB x rB - vA - wA x rA) . d
static b3DiffRow* b3DiffAddPointRow( b3DiffStepTrace* trace, int a, int b, b3Vec3 rA, b3Vec3 rB, b3Vec3 d )
{
	b3DiffRow* row = b3DiffPushRow( trace );
	if ( row == NULL )
	{
		return NULL;
	}
	row->bodyA = a;
	row->bodyB = b;
	b3DiffSet3( row->linA, b3Neg( d ) );
	b3DiffSet3( row->angA, b3Neg( b3Cross( rA, d ) ) );
	b3DiffSet3( row->linB, d );
	b3DiffSet3( row->angB, b3Cross( rB, d ) );
	b3DiffCopyCouple( row );
	return row;
}

// Row for the relative angular velocity along d: (wB - wA) . d
static void b3DiffAddAngularRow( b3DiffStepTrace* trace, int a, int b, b3Vec3 d )
{
	b3DiffRow* row = b3DiffPushRow( trace );
	if ( row == NULL )
	{
		return;
	}
	row->bodyA = a;
	row->bodyB = b;
	b3DiffSet3( row->angA, b3Neg( d ) );
	b3DiffSet3( row->angB, d );
	b3DiffCopyCouple( row );
}

static b3Vec3 b3DiffBodyVelocity( const b3DiffStepTrace* trace, int index, b3Vec3 r )
{
	if ( index < 0 )
	{
		return b3Vec3_zero;
	}
	const b3DiffBodyState* s = trace->bodies + index;
	b3Vec3 v = { s->linVel1[0], s->linVel1[1], s->linVel1[2] };
	b3Vec3 w = { s->angVel1[0], s->angVel1[1], s->angVel1[2] };
	return b3Add( v, b3Cross( w, r ) );
}

static b3Vec3 b3DiffBodySpin( const b3DiffStepTrace* trace, int index )
{
	if ( index < 0 )
	{
		return b3Vec3_zero;
	}
	const float* w = trace->bodies[index].angVel1;
	return (b3Vec3){ w[0], w[1], w[2] };
}

static void b3DiffAddDamper( b3DiffStepTrace* trace, int a, int b, b3Vec3 rA, b3Vec3 rB, b3Vec3 d, float damping )
{
	if ( trace->damperCount == trace->damperCapacity )
	{
		int cap = trace->damperCapacity > 0 ? 2 * trace->damperCapacity : 8;
		b3DiffRow* grown = (b3DiffRow*)realloc( trace->dampers, (size_t)cap * sizeof( b3DiffRow ) );
		if ( grown == NULL )
		{
			return;
		}
		trace->dampers = grown;
		trace->damperCapacity = cap;
	}
	// Build the row through the row list's helper, then move it over.
	b3DiffRow* row = b3DiffAddPointRow( trace, a, b, rA, rB, d );
	if ( row == NULL )
	{
		return;
	}
	row->damping = damping;
	trace->dampers[trace->damperCount++] = *row;
	trace->rowCount -= 1;
}

static uint64_t b3DiffMakeRowKey( uint8_t tag, uint32_t index1, uint32_t gen, uint32_t sub )
{
	return ( (uint64_t)tag << 56 ) | ( (uint64_t)( index1 & 0xFFFFFu ) << 36 ) |
		   ( (uint64_t)( gen & 0xFFFFu ) << 20 ) | (uint64_t)( sub & 0xFFFFFu );
}

static void b3DiffAddSlideManifold( b3DiffStepTrace* trace, int a, int b, int normalStart, int normalCount, float mu,
									b3Vec3 rA, b3Vec3 rB, b3Vec3 s, uint64_t key )
{
	if ( trace->slideCount == trace->slideCapacity )
	{
		int cap = trace->slideCapacity > 0 ? 2 * trace->slideCapacity : 8;
		b3DiffSlideManifold* grown = (b3DiffSlideManifold*)realloc( trace->slides, (size_t)cap * sizeof( b3DiffSlideManifold ) );
		if ( grown == NULL )
		{
			return;
		}
		trace->slides = grown;
		trace->slideCapacity = cap;
	}
	b3DiffSlideManifold* sm = trace->slides + trace->slideCount++;
	memset( sm, 0, sizeof( *sm ) );
	sm->bodyA = a;
	sm->bodyB = b;
	sm->normalStart = normalStart;
	sm->normalCount = normalCount;
	sm->mu = mu;
	sm->key = key;
	// J_slip = [-s, -(rA x s), +s, +(rB x s)], so impulse -mu*N along J_slip opposes slip velocity.
	b3DiffSet3( sm->slipLinA, b3Neg( s ) );
	b3DiffSet3( sm->slipAngA, b3Neg( b3Cross( rA, s ) ) );
	b3DiffSet3( sm->slipLinB, s );
	b3DiffSet3( sm->slipAngB, b3Cross( rB, s ) );
}

typedef struct b3DiffSoft
{
	float rate;
	float biasRate;
	float massScale;
} b3DiffSoft;

static void b3DiffCaptureManifold( b3DiffStepTrace* trace, int a, int b, float mu, b3DiffSoft soft, const b3Manifold* m,
								   b3ContactId contactId, int manifoldIdx, int* nextBlockId )
{
	b3Vec3 n = m->normal;
	b3Vec3 rA = b3Vec3_zero, rB = b3Vec3_zero;
	float normalSum = 0.0f;
	int first = trace->rowCount;
	int active = 0;
	const uint32_t mBase = (uint32_t)manifoldIdx * 16u;
	for ( int i = 0; i < m->pointCount; ++i )
	{
		const b3ManifoldPoint* mp = m->points + i;
		if ( mp->normalImpulse <= 0.0f )
		{
			continue;
		}
		b3DiffRow* row = b3DiffAddPointRow( trace, a, b, mp->anchorA, mp->anchorB, n );
		if ( row == NULL )
		{
			return;
		}
		row->positionRate = soft.rate;
		row->biasRate = soft.biasRate;
		row->massScale = soft.massScale;
		row->blockId = ( *nextBlockId )++;
		row->flags = (uint8_t)( b3_diffRowSolve | b3_diffRowRelax | b3_diffRowWarmStart );
		row->key = b3DiffMakeRowKey( 2u, (uint32_t)contactId.index1, (uint32_t)contactId.generation, mBase + (uint32_t)i );
		rA = b3Add( rA, mp->anchorA );
		rB = b3Add( rB, mp->anchorB );
		normalSum += mp->normalImpulse;
		active += 1;
	}
	trace->contactPointCount += active;
	if ( active == 0 || mu <= 0.0f )
	{
		return;
	}

	// Box3D applies friction once per manifold, at its centre.
	rA = b3MulSV( 1.0f / (float)active, rA );
	rB = b3MulSV( 1.0f / (float)active, rB );
	b3Vec3 vRel = b3Sub( b3DiffBodyVelocity( trace, b, rB ), b3DiffBodyVelocity( trace, a, rA ) );
	b3Vec3 vt = b3MulSub( vRel, b3Dot( vRel, n ), n );
	float slip = b3Length( vt );
	float frictionMag = b3Length( m->frictionImpulse );
	bool sliding = slip > 1.0e-3f && frictionMag >= 0.9f * mu * normalSum;
	float twist = b3Dot( b3Sub( b3DiffBodySpin( trace, b ), b3DiffBodySpin( trace, a ) ), n );

	if ( sliding )
	{
		b3Vec3 s = b3MulSV( 1.0f / slip, vt );
		b3Vec3 across = b3Normalize( b3Cross( n, s ) );
		b3DiffAddDamper( trace, a, b, rA, rB, across, mu * normalSum / slip );
		uint64_t slideKey = b3DiffMakeRowKey( 3u, (uint32_t)contactId.index1, (uint32_t)contactId.generation, mBase );
		b3DiffAddSlideManifold( trace, a, b, first, active, mu, rA, rB, s, slideKey );
		if ( b3AbsFloat( twist ) < 1.0e-2f )
		{
			int twIdx = trace->rowCount;
			b3DiffAddAngularRow( trace, a, b, n );
			if ( trace->rowCount > twIdx )
			{
				trace->rows[twIdx].blockId = ( *nextBlockId )++;
				trace->rows[twIdx].flags = (uint8_t)( b3_diffRowRelax | b3_diffRowWarmStart );
				trace->rows[twIdx].key = b3DiffMakeRowKey( 2u, (uint32_t)contactId.index1, (uint32_t)contactId.generation, mBase + 12u );
			}
		}
		trace->slidingManifoldCount += 1;
	}
	else
	{
		b3Vec3 t1, t2;
		b3DiffPerpBasis( n, &t1, &t2 );
		int fricBlock = ( *nextBlockId )++;
		int fStart = trace->rowCount;
		b3DiffAddPointRow( trace, a, b, rA, rB, t1 );
		b3DiffAddPointRow( trace, a, b, rA, rB, t2 );
		for ( int r = fStart; r < trace->rowCount; ++r )
		{
			trace->rows[r].blockId = fricBlock;
			trace->rows[r].flags = (uint8_t)( b3_diffRowRelax | b3_diffRowWarmStart );
			trace->rows[r].key =
				b3DiffMakeRowKey( 2u, (uint32_t)contactId.index1, (uint32_t)contactId.generation, mBase + 8u + (uint32_t)( r - fStart ) );
		}
		int twStart = trace->rowCount;
		b3DiffAddAngularRow( trace, a, b, n );
		if ( trace->rowCount > twStart )
		{
			trace->rows[twStart].blockId = ( *nextBlockId )++;
			trace->rows[twStart].flags = (uint8_t)( b3_diffRowRelax | b3_diffRowWarmStart );
			trace->rows[twStart].key =
				b3DiffMakeRowKey( 2u, (uint32_t)contactId.index1, (uint32_t)contactId.generation, mBase + 12u );
		}
		trace->stickingManifoldCount += 1;
	}
}

// From b3MakeSoft(hertz, zeta, h): rate = h * massScale * biasRate, the share of a position
// error the biased solve removes in one sub-step, and massScale itself.
static b3DiffSoft b3DiffSoftness( float hertz, float zeta, float h )
{
	b3DiffSoft soft = { 0.0f, 0.0f, 1.0f };
	if ( hertz <= 0.0f || h <= 0.0f )
	{
		return soft;
	}
	float omega = 2.0f * B3_PI * hertz;
	float a1 = 2.0f * zeta + h * omega;
	float a2 = h * omega * a1;
	if ( a1 <= 0.0f )
	{
		return soft;
	}
	soft.massScale = a2 / ( 1.0f + a2 );
	soft.biasRate = omega / a1;
	soft.rate = h * soft.massScale * soft.biasRate;
	return soft;
}

static void b3DiffCaptureJointRows( b3DiffStepTrace* trace, b3JointId joint, int a, int b, int* nextBlockId );

static void b3DiffCaptureJoint( b3DiffStepTrace* trace, b3JointId joint, int a, int b, float h, int* nextBlockId )
{
	int first = trace->rowCount;
	b3DiffCaptureJointRows( trace, joint, a, b, nextBlockId );
	float hertz = 0.0f, zeta = 0.0f;
	b3Joint_GetConstraintTuning( joint, &hertz, &zeta );
	b3DiffSoft soft = b3DiffSoftness( b3MinFloat( hertz, 0.25f / h ), zeta, h );
	for ( int r = first; r < trace->rowCount; ++r )
	{
		trace->rows[r].positionRate = soft.rate;
		trace->rows[r].biasRate = soft.biasRate;
		trace->rows[r].massScale = soft.massScale;
		trace->rows[r].flags =
			(uint8_t)( b3_diffRowSolve | b3_diffRowRelax | b3_diffRowCoupleInSolve | b3_diffRowWarmStart );
		trace->rows[r].key =
			b3DiffMakeRowKey( 1u, (uint32_t)joint.index1, (uint32_t)joint.generation, (uint32_t)( r - first ) );
	}
}

static void b3DiffCaptureJointRows( b3DiffStepTrace* trace, b3JointId joint, int a, int b, int* nextBlockId )
{
	b3JointType type = b3Joint_GetType( joint );
	if ( type == b3_filterJoint )
	{
		return;
	}
	b3BodyId bodyA = b3Joint_GetBodyA( joint );
	b3BodyId bodyB = b3Joint_GetBodyB( joint );
	b3Transform frameA = b3Joint_GetLocalFrameA( joint );
	b3Transform frameB = b3Joint_GetLocalFrameB( joint );
	b3Vec3 cA = b3ToVec3( b3Body_GetWorldCenter( bodyA ) );
	b3Vec3 cB = b3ToVec3( b3Body_GetWorldCenter( bodyB ) );
	b3Vec3 pA = b3ToVec3( b3Body_GetWorldPoint( bodyA, frameA.p ) );
	b3Vec3 pB = b3ToVec3( b3Body_GetWorldPoint( bodyB, frameB.p ) );
	b3Vec3 rA = b3Sub( pA, cA ), rB = b3Sub( pB, cB );
	// A revolute joint turns about frame A's z axis; a prismatic joint slides along its x
	// axis (prismatic_joint.c reads axisX, whatever its header comment says).
	b3Quat qA = b3MulQuat( b3Body_GetRotation( bodyA ), frameA.q );
	b3Vec3 axis = b3RotateVector( qA, type == b3_prismaticJoint ? b3Vec3_axisX : b3Vec3_axisZ );
	const b3Vec3 ex = b3Vec3_axisX, ey = b3Vec3_axisY, ez = b3Vec3_axisZ;
	b3Vec3 t1, t2;

	// Emit blocks in Box3D's exact solver order: angular block first, linear block second.
	switch ( type )
	{
		case b3_distanceJoint:
		{
			if ( b3DistanceJoint_IsSpringEnabled( joint ) )
			{
				trace->unmodeledJointCount += 1;
				return;
			}
			b3Vec3 d = b3Sub( pB, pA );
			float len = b3Length( d );
			if ( len < 1.0e-6f )
			{
				return;
			}
			int blk = ( *nextBlockId )++;
			int s = trace->rowCount;
			b3DiffAddPointRow( trace, a, b, rA, rB, b3MulSV( 1.0f / len, d ) );
			for ( int r = s; r < trace->rowCount; ++r ) trace->rows[r].blockId = blk;
			break;
		}
		case b3_sphericalJoint:
		{
			int blk = ( *nextBlockId )++;
			int s = trace->rowCount;
			b3DiffAddPointRow( trace, a, b, rA, rB, ex );
			b3DiffAddPointRow( trace, a, b, rA, rB, ey );
			b3DiffAddPointRow( trace, a, b, rA, rB, ez );
			for ( int r = s; r < trace->rowCount; ++r ) trace->rows[r].blockId = blk;
			break;
		}
		case b3_revoluteJoint:
		{
			int angBlk = ( *nextBlockId )++;
			int s0 = trace->rowCount;
			b3DiffPerpBasis( axis, &t1, &t2 );
			b3DiffAddAngularRow( trace, a, b, t1 );
			b3DiffAddAngularRow( trace, a, b, t2 );
			for ( int r = s0; r < trace->rowCount; ++r ) trace->rows[r].blockId = angBlk;

			int linBlk = ( *nextBlockId )++;
			int s1 = trace->rowCount;
			b3DiffAddPointRow( trace, a, b, rA, rB, ex );
			b3DiffAddPointRow( trace, a, b, rA, rB, ey );
			b3DiffAddPointRow( trace, a, b, rA, rB, ez );
			for ( int r = s1; r < trace->rowCount; ++r ) trace->rows[r].blockId = linBlk;
			break;
		}
		case b3_weldJoint:
		{
			int angBlk = ( *nextBlockId )++;
			int s0 = trace->rowCount;
			b3DiffAddAngularRow( trace, a, b, ex );
			b3DiffAddAngularRow( trace, a, b, ey );
			b3DiffAddAngularRow( trace, a, b, ez );
			for ( int r = s0; r < trace->rowCount; ++r ) trace->rows[r].blockId = angBlk;

			int linBlk = ( *nextBlockId )++;
			int s1 = trace->rowCount;
			b3DiffAddPointRow( trace, a, b, rA, rB, ex );
			b3DiffAddPointRow( trace, a, b, rA, rB, ey );
			b3DiffAddPointRow( trace, a, b, rA, rB, ez );
			for ( int r = s1; r < trace->rowCount; ++r ) trace->rows[r].blockId = linBlk;
			break;
		}
		case b3_prismaticJoint:
		{
			int angBlk = ( *nextBlockId )++;
			int s0 = trace->rowCount;
			b3DiffAddAngularRow( trace, a, b, ex );
			b3DiffAddAngularRow( trace, a, b, ey );
			b3DiffAddAngularRow( trace, a, b, ez );
			for ( int r = s0; r < trace->rowCount; ++r ) trace->rows[r].blockId = angBlk;

			// Anchor B's offset across the axis is held: its lever arm on A runs to anchor B.
			int linBlk = ( *nextBlockId )++;
			int s1 = trace->rowCount;
			b3Vec3 rAB = b3Sub( pB, cA );
			b3DiffPerpBasis( axis, &t1, &t2 );
			b3DiffAddPointRow( trace, a, b, rAB, rB, t1 );
			b3DiffAddPointRow( trace, a, b, rAB, rB, t2 );
			for ( int r = s1; r < trace->rowCount; ++r ) trace->rows[r].blockId = linBlk;
			break;
		}
		default:
			trace->unmodeledJointCount += 1;
			return;
	}
	trace->jointCount += 1;
}

typedef struct b3DiffIdSet
{
	uint64_t* keys;
	int count;
	int capacity;
} b3DiffIdSet;

// Returns true if key was not yet present (and inserts it).
static bool b3DiffIdSetInsert( b3DiffIdSet* set, uint64_t key )
{
	for ( int i = 0; i < set->count; ++i )
	{
		if ( set->keys[i] == key )
		{
			return false;
		}
	}
	if ( set->count == set->capacity )
	{
		int cap = set->capacity > 0 ? 2 * set->capacity : 64;
		uint64_t* keys = (uint64_t*)realloc( set->keys, (size_t)cap * sizeof( uint64_t ) );
		if ( keys == NULL )
		{
			return true;
		}
		set->keys = keys;
		set->capacity = cap;
	}
	set->keys[set->count++] = key;
	return true;
}

static uint64_t b3DiffContactKey( b3ContactId id )
{
	// One world per trace, so the world index is left out.
	return ( (uint64_t)(uint32_t)id.index1 << 32 ) | (uint64_t)id.generation;
}

static uint64_t b3DiffJointKey( b3JointId id )
{
	return ( (uint64_t)(uint32_t)id.index1 << 32 ) | ( (uint64_t)id.world0 << 16 ) | (uint64_t)id.generation;
}

static void b3DiffCaptureJoints( b3DiffStepTrace* trace, const b3BodyId* bodyIds, int bodyCount, float h,
								 int* nextBlockId )
{
	b3DiffIdSet seen = { 0 };
	b3JointId* joints = NULL;
	int jointCap = 0;
	for ( int i = 0; i < trace->bodyCount; ++i )
	{
		b3BodyId id = trace->bodies[i].bodyId;
		if ( B3_IS_NULL( id ) )
		{
			continue;
		}
		int count = b3Body_GetJointCount( id );
		if ( count > jointCap )
		{
			b3JointId* grown = (b3JointId*)realloc( joints, (size_t)count * sizeof( b3JointId ) );
			if ( grown == NULL )
			{
				continue;
			}
			joints = grown;
			jointCap = count;
		}
		int n = count > 0 ? b3Body_GetJoints( id, joints, count ) : 0;
		for ( int j = 0; j < n; ++j )
		{
			if ( b3DiffIdSetInsert( &seen, b3DiffJointKey( joints[j] ) ) == false )
			{
				continue;
			}
			int a = b3DiffFindBody( bodyIds, bodyCount, b3Joint_GetBodyA( joints[j] ) );
			int b = b3DiffFindBody( bodyIds, bodyCount, b3Joint_GetBodyB( joints[j] ) );
			b3DiffCaptureJoint( trace, joints[j], a, b, h, nextBlockId );
		}
	}
	free( joints );
	free( seen.keys );
}

void b3DiffStepTrace_Init( b3DiffStepTrace* trace )
{
	memset( trace, 0, sizeof( *trace ) );
}

void b3DiffStepTrace_Destroy( b3DiffStepTrace* trace )
{
	if ( trace == NULL )
	{
		return;
	}
	free( trace->bodies );
	free( trace->rows );
	free( trace->dampers );
	free( trace->slides );
	memset( trace, 0, sizeof( *trace ) );
}

static void b3DiffReadState( b3BodyId id, float pos[3], float quat[4], float v[3], float w[3] )
{
	b3WorldTransform xf = b3Body_GetTransform( id );
	b3Vec3 lv = b3Body_GetLinearVelocity( id );
	b3Vec3 av = b3Body_GetAngularVelocity( id );
	pos[0] = (float)xf.p.x;
	pos[1] = (float)xf.p.y;
	pos[2] = (float)xf.p.z;
	quat[0] = xf.q.v.x;
	quat[1] = xf.q.v.y;
	quat[2] = xf.q.v.z;
	quat[3] = xf.q.s;
	b3DiffSet3( v, lv );
	b3DiffSet3( w, av );
}

void b3DiffCaptureStep( b3WorldId worldId, const b3BodyId* bodyIds, int bodyCount, float dt, int subStepCount,
						const float* forcesOpt, const float* torquesOpt, b3DiffStepTrace* trace )
{
	b3DiffStepTrace_Destroy( trace );
	trace->dt = dt;
	trace->subStepCount = subStepCount > 0 ? subStepCount : 1;
	b3Vec3 g = b3World_GetGravity( worldId );
	b3DiffSet3( trace->gravity, g );
	trace->bodyCount = bodyCount > 0 ? bodyCount : 0;
	if ( bodyCount > 0 )
	{
		trace->bodies = (b3DiffBodyState*)calloc( (size_t)bodyCount, sizeof( b3DiffBodyState ) );
		if ( trace->bodies == NULL )
		{
			trace->bodyCount = 0;
		}
	}

	for ( int i = 0; i < trace->bodyCount; ++i )
	{
		b3DiffBodyState* s = trace->bodies + i;
		s->bodyId = bodyIds[i];
		s->quat0[3] = s->quat1[3] = 1.0f;
		if ( b3Body_IsValid( bodyIds[i] ) == false )
		{
			s->bodyId = b3_nullBodyId;
			continue;
		}
		b3BodyId id = bodyIds[i];
		b3DiffReadState( id, s->pos0, s->quat0, s->linVel0, s->angVel0 );
		s->isDynamic = b3Body_GetType( id ) == b3_dynamicBody;
		b3DiffSet3( s->localCenter, b3Body_GetLocalCenter( id ) );
		s->linearDamping = b3Body_GetLinearDamping( id );
		s->angularDamping = b3Body_GetAngularDamping( id );
		s->gravityScale = b3Body_GetGravityScale( id );
		if ( s->isDynamic )
		{
			b3MassData md = b3Body_GetMassData( id );
			s->invMass = md.mass > 0.0f ? 1.0f / md.mass : 0.0f;
			b3DiffWorldInvInertia( b3Body_GetRotation( id ), &md.inertia, s->invIWorld );
			const b3Matrix3* I = &md.inertia;
			const float rowMajor[9] = { I->cx.x, I->cy.x, I->cz.x, I->cx.y, I->cy.y, I->cz.y, I->cx.z, I->cy.z, I->cz.z };
			memcpy( s->inertiaLocal, rowMajor, sizeof( rowMajor ) );
			const b3Body* body = b3GetBodyFullId( b3GetWorldFromId( worldId ), id );
			s->gyroscopic = ( body->flags & b3_enableGyroscopicTorque ) != 0;
			if ( forcesOpt != NULL )
			{
				b3Vec3 f = { forcesOpt[3 * i + 0], forcesOpt[3 * i + 1], forcesOpt[3 * i + 2] };
				b3Body_ApplyForceToCenter( id, f, true );
				b3DiffSet3( s->force, f );
			}
			if ( torquesOpt != NULL )
			{
				b3Vec3 t = { torquesOpt[3 * i + 0], torquesOpt[3 * i + 1], torquesOpt[3 * i + 2] };
				b3Body_ApplyTorque( id, t, true );
				b3DiffSet3( s->torque, t );
			}
		}
	}

	// Box3D prepares joints from the state at the start of the step, so their rows are
	// taken now; contacts are taken after, when the step's impulses are known.
	const float h = dt / (float)trace->subStepCount;
	int nextBlockId = 0;
	b3DiffCaptureJoints( trace, bodyIds, bodyCount, h, &nextBlockId );

	b3World_Step( worldId, dt, trace->subStepCount );

	for ( int i = 0; i < trace->bodyCount; ++i )
	{
		b3DiffBodyState* s = trace->bodies + i;
		if ( B3_IS_NULL( s->bodyId ) )
		{
			continue;
		}
		b3DiffReadState( s->bodyId, s->pos1, s->quat1, s->linVel1, s->angVel1 );
	}

	// Box3D's contact softness (physics_world.c): contacts with a static body are twice as stiff.
	const b3World* world = b3GetWorldFromId( worldId );
	const float contactHertz = b3MinFloat( world->contactHertz, 0.125f / h );
	const b3DiffSoft contactSoft = b3DiffSoftness( contactHertz, world->contactDampingRatio, h );
	const b3DiffSoft staticSoft = b3DiffSoftness( 2.0f * contactHertz, 0.5f * world->contactDampingRatio, h );

	b3DiffIdSet seen = { 0 };
	b3ContactData* contacts = NULL;
	int contactCap = 0;
	for ( int i = 0; i < trace->bodyCount; ++i )
	{
		b3BodyId id = trace->bodies[i].bodyId;
		if ( B3_IS_NULL( id ) )
		{
			continue;
		}
		int cap = b3Body_GetContactCapacity( id );
		if ( cap > contactCap )
		{
			b3ContactData* grown = (b3ContactData*)realloc( contacts, (size_t)cap * sizeof( b3ContactData ) );
			if ( grown == NULL )
			{
				continue;
			}
			contacts = grown;
			contactCap = cap;
		}
		int n = cap > 0 ? b3Body_GetContactData( id, contacts, cap ) : 0;
		for ( int c = 0; c < n; ++c )
		{
			if ( b3DiffIdSetInsert( &seen, b3DiffContactKey( contacts[c].contactId ) ) == false )
			{
				continue;
			}
			int a = b3DiffFindBody( bodyIds, bodyCount, b3Shape_GetBody( contacts[c].shapeIdA ) );
			int b = b3DiffFindBody( bodyIds, bodyCount, b3Shape_GetBody( contacts[c].shapeIdB ) );
			b3BodyId bodyA = b3Shape_GetBody( contacts[c].shapeIdA );
			b3BodyId bodyB = b3Shape_GetBody( contacts[c].shapeIdB );
			bool touchesStatic = b3Body_GetType( bodyA ) == b3_staticBody || b3Body_GetType( bodyB ) == b3_staticBody;
			float mu = sqrtf( b3Shape_GetFriction( contacts[c].shapeIdA ) * b3Shape_GetFriction( contacts[c].shapeIdB ) );
			b3DiffSoft soft = touchesStatic ? staticSoft : contactSoft;
			for ( int m = 0; m < contacts[c].manifoldCount; ++m )
			{
				b3DiffCaptureManifold( trace, a, b, mu, soft, contacts[c].manifolds + m, contacts[c].contactId, m,
									   &nextBlockId );
			}
		}
	}
	free( contacts );
	free( seen.keys );
}
