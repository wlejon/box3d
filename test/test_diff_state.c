// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "body.h"
#include "constraint_graph.h"
#include "contact.h"
#include "joint.h"
#include "physics_world.h"
#include "sensor.h"
#include "solver_set.h"
#include "table.h"
#include "test_macros.h"

#include "box3d/box3d.h"
#include "box3d/diff.h"
#include "box3d/math_functions.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined( _MSC_VER )
#include <malloc.h>
#endif

typedef struct DiffStateScene
{
	b3WorldId worldId;
	b3BodyId pushed;	// the body trial steps push
	b3BodyId falling;	// in free fall, with a force waiting for the next step
	b3BodyId sleeper;	// resting and asleep, away from the others
} DiffStateScene;

static DiffStateScene MakeScene( void )
{
	DiffStateScene s;
	b3WorldDef worldDef = b3DefaultWorldDef();
	s.worldId = b3CreateWorld( &worldDef );

	b3BodyDef groundDef = b3DefaultBodyDef();
	groundDef.position = (b3Pos){ 0.0f, -0.5f, 0.0f };
	b3BodyId ground = b3CreateBody( s.worldId, &groundDef );
	b3ShapeDef shapeDef = b3DefaultShapeDef();
	b3BoxHull groundBox = b3MakeBoxHull( 50.0f, 0.5f, 50.0f );
	b3CreateHullShape( ground, &shapeDef, &groundBox.base );

	b3BoxHull boxHull = b3MakeBoxHull( 0.5f, 0.5f, 0.5f );
	const b3HullData* box = &boxHull.base;
	b3BodyDef def = b3DefaultBodyDef();
	def.type = b3_dynamicBody;

	def.position = (b3Pos){ 0.0f, 0.5f, 0.0f };
	s.pushed = b3CreateBody( s.worldId, &def );
	b3CreateHullShape( s.pushed, &shapeDef, box );

	def.position = (b3Pos){ 10.0f, 5.0f, 0.0f };
	s.falling = b3CreateBody( s.worldId, &def );
	b3CreateHullShape( s.falling, &shapeDef, box );

	def.position = (b3Pos){ -10.0f, 0.5f, 0.0f };
	s.sleeper = b3CreateBody( s.worldId, &def );
	b3CreateHullShape( s.sleeper, &shapeDef, box );
	b3Body_SetAwake( s.sleeper, false );

	b3Body_ApplyForceToCenter( s.falling, (b3Vec3){ 30.0f, 0.0f, 0.0f }, true );
	return s;
}

// Trial steps between a save and a restore leave no trace: the next step goes exactly
// as it goes in a twin world that never took them.
static int SaveRestoreUndoesTrialSteps( void )
{
	DiffStateScene a = MakeScene();
	DiffStateScene twin = MakeScene();

	ENSURE( b3Body_IsAwake( a.sleeper ) == false );

	b3DiffWorldState* saved = b3DiffSaveWorldState( a.worldId );
	ENSURE( saved != NULL );

	const float push[3] = { 20.0f, 0.0f, 5.0f };
	b3DiffStepTrace trace;
	b3DiffStepTrace_Init( &trace );
	for ( int i = 0; i < 30; ++i )
	{
		b3DiffCaptureStep( a.worldId, &a.pushed, 1, 1.0f / 30.0f, 4, push, NULL, &trace );
	}
	b3DiffStepTrace_Destroy( &trace );
	// The trial moved the falling body a long way and pushed the box.
	ENSURE( b3Body_GetPosition( a.falling ).y < 2.0f );

	b3DiffRestoreWorldState( saved );
	b3DiffWorldState_Destroy( saved );

	ENSURE( b3Body_IsAwake( a.sleeper ) == false );

	b3World_Step( a.worldId, 1.0f / 60.0f, 4 );
	b3World_Step( twin.worldId, 1.0f / 60.0f, 4 );

	const b3BodyId bodiesA[3] = { a.pushed, a.falling, a.sleeper };
	const b3BodyId bodiesB[3] = { twin.pushed, twin.falling, twin.sleeper };
	for ( int i = 0; i < 3; ++i )
	{
		b3Pos pa = b3Body_GetPosition( bodiesA[i] );
		b3Pos pb = b3Body_GetPosition( bodiesB[i] );
		// The box on the floor starts its contact from the warm-starting impulses the trial
		// left (they are not part of the saved state): a few hundredths of a millimetre.
		const float tol = i == 0 ? 1e-4f : 1e-6f;
		ENSURE_SMALL( pa.x - pb.x, tol );
		ENSURE_SMALL( pa.y - pb.y, tol );
		ENSURE_SMALL( pa.z - pb.z, tol );
		b3Vec3 va = b3Body_GetLinearVelocity( bodiesA[i] );
		b3Vec3 vb = b3Body_GetLinearVelocity( bodiesB[i] );
		const float vtol = i == 0 ? 1e-2f : 1e-5f;
		ENSURE_SMALL( va.x - vb.x, vtol );
		ENSURE_SMALL( va.y - vb.y, vtol );
		ENSURE_SMALL( va.z - vb.z, vtol );
	}
	// The waiting force was put back, so the falling body moved in x on the real step.
	// (30 N on the 1000 kg box for 1/60 s: 0.0005 m/s.)
	ENSURE( b3Body_GetLinearVelocity( a.falling ).x > 0.00045f );
	ENSURE( b3Body_IsAwake( a.sleeper ) == false );

	b3DestroyWorld( a.worldId );
	b3DestroyWorld( twin.worldId );
	return 0;
}

// Full-world snapshot/restore must produce bit-identical trajectories across two worlds
// with stacked boxes resting on the ground, warm-starting ON, and staggered rollbacks.
static b3WorldId MakeStackedScene( b3BodyId bodies[5] )
{
	b3WorldDef wd = b3DefaultWorldDef();
	wd.workerCount = 1;
	b3WorldId worldId = b3CreateWorld( &wd );

	b3BodyDef groundDef = b3DefaultBodyDef();
	groundDef.position = (b3Pos){ 0.0f, -0.5f, 0.0f };
	b3BodyId ground = b3CreateBody( worldId, &groundDef );
	b3ShapeDef sd = b3DefaultShapeDef();
	b3BoxHull groundBox = b3MakeBoxHull( 40.0f, 0.5f, 40.0f );
	b3CreateHullShape( ground, &sd, &groundBox.base );

	b3BoxHull boxHull = b3MakeBoxHull( 0.45f, 0.45f, 0.45f );
	for ( int i = 0; i < 5; ++i )
	{
		b3BodyDef bd = b3DefaultBodyDef();
		bd.type = b3_dynamicBody;
		bd.position = (b3Pos){ ( i & 1 ) * 0.03f, 0.45f + i * 0.905f, 0.0f };
		bodies[i] = b3CreateBody( worldId, &bd );
		b3CreateHullShape( bodies[i], &sd, &boxHull.base );
	}
	return worldId;
}

static int WorldSnapshotBitExactRollbackTest( void )
{
	b3BodyId bodiesA[5], bodiesB[5];
	b3WorldId worldA = MakeStackedScene( bodiesA );
	b3WorldId worldB = MakeStackedScene( bodiesB );

	// Settle the 5-box stack on the ground for 40 frames.
	for ( int f = 0; f < 40; ++f )
	{
		b3World_Step( worldA, 1.0f / 60.0f, 4 );
		b3World_Step( worldB, 1.0f / 60.0f, 4 );
	}

	b3WorldSnapshot snapA40 = b3World_TakeSnapshot( worldA );
	b3WorldSnapshot snapB40 = b3World_TakeSnapshot( worldB );
	ENSURE( snapA40.data != NULL && snapA40.size > 0 );
	ENSURE( snapA40.size == snapB40.size );
	ENSURE( memcmp( snapA40.data, snapB40.data, (size_t)snapA40.size ) == 0 );

	// Corrupt snapshot must be rejected atomically without mutating the world.
	snapB40.data[snapB40.size - 1] ^= 0xFFu;
	ENSURE( b3World_RestoreSnapshot( worldB, snapB40.data, snapB40.size ) == false );
	b3FreeSnapshot( snapB40 );

	// Diverge worldA for 30 frames with wrong impulses, then roll back to frame 40!
	for ( int f = 0; f < 30; ++f )
	{
		if ( f == 5 )
		{
			b3Body_ApplyLinearImpulseToCenter( bodiesA[2], (b3Vec3){ 250.0f, 0.0f, 80.0f }, true );
		}
		b3World_Step( worldA, 1.0f / 60.0f, 4 );
	}
	ENSURE( b3World_RestoreSnapshot( worldA, snapA40.data, snapA40.size ) == true );

	// Now step both worlds 120 more frames with identical inputs, rolling worldB back at frame 80.
	b3WorldSnapshot snapB80 = { NULL, 0 };
	for ( int f = 41; f <= 160; ++f )
	{
		if ( f == 55 )
		{
			b3Body_ApplyLinearImpulseToCenter( bodiesA[0], (b3Vec3){ 120.0f, 0.0f, 0.0f }, true );
			b3Body_ApplyLinearImpulseToCenter( bodiesB[0], (b3Vec3){ 120.0f, 0.0f, 0.0f }, true );
		}
		if ( f == 100 )
		{
			b3Body_ApplyLinearImpulseToCenter( bodiesA[3], (b3Vec3){ -90.0f, 0.0f, 40.0f }, true );
			b3Body_ApplyLinearImpulseToCenter( bodiesB[3], (b3Vec3){ -90.0f, 0.0f, 40.0f }, true );
		}
		b3World_Step( worldA, 1.0f / 60.0f, 4 );
		b3World_Step( worldB, 1.0f / 60.0f, 4 );

		if ( f == 80 )
		{
			snapB80 = b3World_TakeSnapshot( worldB );
		}
		if ( f == 110 )
		{
			// Roll worldB back 30 frames and replay 81..110!
			ENSURE( b3World_RestoreSnapshot( worldB, snapB80.data, snapB80.size ) == true );
			for ( int rf = 81; rf <= 110; ++rf )
			{
				if ( rf == 100 )
				{
					b3Body_ApplyLinearImpulseToCenter( bodiesB[3], (b3Vec3){ -90.0f, 0.0f, 40.0f }, true );
				}
				b3World_Step( worldB, 1.0f / 60.0f, 4 );
			}
		}
	}

	// Exact bit-for-bit body poses, velocities, AND serialized world snapshots!
	for ( int i = 0; i < 5; ++i )
	{
		b3WorldTransform ta = b3Body_GetTransform( bodiesA[i] );
		b3WorldTransform tb = b3Body_GetTransform( bodiesB[i] );
		b3Vec3 va = b3Body_GetLinearVelocity( bodiesA[i] );
		b3Vec3 vb = b3Body_GetLinearVelocity( bodiesB[i] );
		b3Vec3 wa = b3Body_GetAngularVelocity( bodiesA[i] );
		b3Vec3 wb = b3Body_GetAngularVelocity( bodiesB[i] );
		ENSURE( memcmp( &ta, &tb, sizeof( ta ) ) == 0 );
		ENSURE( memcmp( &va, &vb, sizeof( va ) ) == 0 );
		ENSURE( memcmp( &wa, &wb, sizeof( wa ) ) == 0 );
	}
	b3WorldSnapshot finalA = b3World_TakeSnapshot( worldA );
	b3WorldSnapshot finalB = b3World_TakeSnapshot( worldB );
	ENSURE( finalA.size == finalB.size );
	ENSURE( memcmp( finalA.data, finalB.data, (size_t)finalA.size ) == 0 );

	b3FreeSnapshot( snapA40 );
	b3FreeSnapshot( snapB80 );
	b3FreeSnapshot( finalA );
	b3FreeSnapshot( finalB );
	b3DestroyWorld( worldA );
	b3DestroyWorld( worldB );
	return 0;
}

// Verify b3DiffBackwardRollout's ordered block-GS soft-solve + warm-start carry against
// central finite differences on initial position and off-axis velocity of a prismatic
// slider joint.
static double EvalSliderLoss( float dy, float dvy )
{
	b3WorldDef wd = b3DefaultWorldDef();
	wd.workerCount = 1;
	b3WorldId w = b3CreateWorld( &wd );
	b3BodyDef ad = b3DefaultBodyDef();
	ad.position = (b3Pos){ 0.0f, 2.0f, 0.0f };
	b3BodyId a = b3CreateBody( w, &ad );
	b3ShapeDef sd = b3DefaultShapeDef();
	sd.density = 1.0f / ( 0.4f * 0.4f * 0.4f );
	b3BoxHull small = b3MakeBoxHull( 0.1f, 0.1f, 0.1f );
	b3CreateHullShape( a, &sd, &small.base );

	b3BodyDef bd = b3DefaultBodyDef();
	bd.type = b3_dynamicBody;
	bd.position = (b3Pos){ 0.5f, 2.0f, 0.0f };
	b3BodyId b = b3CreateBody( w, &bd );
	b3BoxHull bh = b3MakeBoxHull( 0.2f, 0.2f, 0.2f );
	b3CreateHullShape( b, &sd, &bh.base );

	b3PrismaticJointDef jd = b3DefaultPrismaticJointDef();
	jd.base.bodyIdA = a;
	jd.base.bodyIdB = b;
	jd.base.localFrameA.p = (b3Vec3){ 0.0f, 0.0f, 0.0f };
	jd.base.localFrameB.p = (b3Vec3){ -0.5f, 0.0f, 0.0f };
	b3CreatePrismaticJoint( w, &jd );

	b3Body_SetTransform( b, (b3Pos){ 0.5f, 2.0f + dy, 0.0f }, b3Quat_identity );
	b3Body_SetLinearVelocity( b, (b3Vec3){ 0.0f, dvy, 0.0f } );
	for ( int s = 0; s < 6; ++s )
	{
		b3Body_ApplyForceToCenter( b, (b3Vec3){ 1.0f, 2.0f, -1.5f }, true );
		b3World_Step( w, 1.0f / 60.0f, 4 );
	}
	b3Pos p = b3Body_GetPosition( b );
	b3Vec3 v = b3Body_GetLinearVelocity( b );
	b3Vec3 om = b3Body_GetAngularVelocity( b );
	double loss = 0.7 * p.x - 0.4 * p.y + 0.5 * p.z + 0.3 * v.x + 0.6 * v.y - 0.2 * v.z +
				  0.5 * om.x - 0.3 * om.y + 0.4 * om.z;
	b3DestroyWorld( w );
	return loss;
}

static int DiffSoftConstraintBiasRolloutTest( void )
{
	b3WorldDef wd = b3DefaultWorldDef();
	wd.workerCount = 1;
	b3WorldId w = b3CreateWorld( &wd );
	b3BodyDef ad = b3DefaultBodyDef();
	ad.position = (b3Pos){ 0.0f, 2.0f, 0.0f };
	b3BodyId a = b3CreateBody( w, &ad );
	b3ShapeDef sd = b3DefaultShapeDef();
	sd.density = 1.0f / ( 0.4f * 0.4f * 0.4f );
	b3BoxHull small = b3MakeBoxHull( 0.1f, 0.1f, 0.1f );
	b3CreateHullShape( a, &sd, &small.base );

	b3BodyDef bd = b3DefaultBodyDef();
	bd.type = b3_dynamicBody;
	bd.position = (b3Pos){ 0.5f, 2.0f, 0.0f };
	b3BodyId b = b3CreateBody( w, &bd );
	b3BoxHull bh = b3MakeBoxHull( 0.2f, 0.2f, 0.2f );
	b3CreateHullShape( b, &sd, &bh.base );

	b3PrismaticJointDef jd = b3DefaultPrismaticJointDef();
	jd.base.bodyIdA = a;
	jd.base.bodyIdB = b;
	jd.base.localFrameA.p = (b3Vec3){ 0.0f, 0.0f, 0.0f };
	jd.base.localFrameB.p = (b3Vec3){ -0.5f, 0.0f, 0.0f };
	b3CreatePrismaticJoint( w, &jd );

	const float force[3] = { 1.0f, 2.0f, -1.5f };
	b3DiffStepTrace traces[6];
	const b3DiffStepTrace* ptrs[6];
	for ( int s = 0; s < 6; ++s )
	{
		b3DiffStepTrace_Init( &traces[s] );
		b3DiffCaptureStep( w, &b, 1, 1.0f / 60.0f, 4, force, NULL, &traces[s] );
		ptrs[s] = &traces[s];
	}
	b3DiffBodyGrad grad = { 0 };
	grad.dPos[0] = 0.7f;
	grad.dPos[1] = -0.4f;
	grad.dPos[2] = 0.5f;
	grad.dLinVel[0] = 0.3f;
	grad.dLinVel[1] = 0.6f;
	grad.dLinVel[2] = -0.2f;
	grad.dAngVel[0] = 0.5f;
	grad.dAngVel[1] = -0.3f;
	grad.dAngVel[2] = 0.4f;

	b3DiffBackwardRollout( ptrs, 6, 1e-6f, &grad, NULL, NULL );

	const float epsP = 1e-4f;
	const float epsV = 1e-2f;
	const double fdPosY = ( EvalSliderLoss( epsP, 0.0f ) - EvalSliderLoss( -epsP, 0.0f ) ) / ( 2.0 * epsP );
	const double fdVelY = ( EvalSliderLoss( 0.0f, epsV ) - EvalSliderLoss( 0.0f, -epsV ) ) / ( 2.0 * epsV );
	ENSURE( fabs( fdPosY ) > 1.0 );
	ENSURE( fabs( (double)grad.dPos[1] - fdPosY ) < 0.01 * fabs( fdPosY ) );
	ENSURE( fabs( (double)grad.dLinVel[1] - fdVelY ) < 0.02 * fabs( fdVelY ) + 1e-3 );

	for ( int s = 0; s < 6; ++s )
	{
		b3DiffStepTrace_Destroy( &traces[s] );
	}
	b3DestroyWorld( w );
	return 0;
}

// Fresh memory in the test below is filled with this, so a byte nothing ever wrote differs
// between two runs of one scene.
static unsigned char s_freshByte;

static void* FilledAlloc( size_t size, int32_t alignment )
{
#if defined( _MSC_VER )
	void* mem = _aligned_malloc( size, (size_t)alignment );
#else
	void* mem = aligned_alloc( (size_t)alignment, size );
#endif
	if ( mem != NULL )
	{
		memset( mem, s_freshByte, size );
	}
	return mem;
}

static void FilledFree( void* mem, size_t size )
{
	(void)size;
#if defined( _MSC_VER )
	_aligned_free( mem );
#else
	free( mem );
#endif
}

// The same for the stack the next calls run on.
static int DirtyStack( void )
{
	volatile unsigned char bytes[64 * 1024];
	for ( int i = 0; i < (int)sizeof( bytes ); ++i )
	{
		bytes[i] = s_freshByte;
	}
	return bytes[s_freshByte];
}

#define FRESH_SNAPSHOTS 6

// How many of each padded struct PoisonPadding has written to, so the test knows the scene
// reached them all.
typedef struct PoisonCounts
{
	int convexCaches, triangleCaches, points, visitors, joints, setItems;
} PoisonCounts;

#define POISON_TAIL( ptr, T, lastField )                                                                                         \
	memset( (uint8_t*)( ptr ) + offsetof( T, lastField ) + sizeof( ( ptr )->lastField ), s_freshByte,                            \
			sizeof( T ) - offsetof( T, lastField ) - sizeof( ( ptr )->lastField ) )

static void PoisonJointPadding( b3JointSim* sims, int count, PoisonCounts* counts )
{
	for ( int i = 0; i < count; ++i )
	{
		b3JointSim* js = sims + i;
		switch ( js->type )
		{
			case b3_distanceJoint:
				POISON_TAIL( &js->distanceJoint, b3DistanceJoint, enableMotor );
				break;
			case b3_revoluteJoint:
				POISON_TAIL( &js->revoluteJoint, b3RevoluteJoint, enableLimit );
				break;
			case b3_prismaticJoint:
				POISON_TAIL( &js->prismaticJoint, b3PrismaticJoint, enableMotor );
				break;
			case b3_wheelJoint:
				POISON_TAIL( &js->wheelJoint, b3WheelJoint, enableSteeringMotor );
				break;
			default:
				continue;
		}
		counts->joints += 1;
	}
}

// Junk in the padding of what a snapshot copies. A compiler may clear padding on its own, and
// another version of it not, so the junk is put there rather than hoped for.
static void PoisonPadding( b3WorldId worldId, PoisonCounts* counts )
{
	b3World* world = b3GetWorldFromId( worldId );
	for ( int i = 0; i < world->contacts.count; ++i )
	{
		b3Contact* c = world->contacts.data + i;
		if ( c->contactId != i )
		{
			continue;
		}
		if ( c->flags & b3_simMeshContact )
		{
			for ( int k = 0; k < c->meshContact.triangleCache.count; ++k )
			{
				POISON_TAIL( &c->meshContact.triangleCache.data[k].cache.simplexCache, b3SimplexCache, indexB );
				counts->triangleCaches += 1;
			}
		}
		else
		{
			POISON_TAIL( &c->convexContact.cache.simplexCache, b3SimplexCache, indexB );
			counts->convexCaches += 1;
		}
		for ( int k = 0; k < c->manifoldCount; ++k )
		{
			for ( int p = 0; p < B3_MAX_MANIFOLD_POINTS; ++p )
			{
				POISON_TAIL( &c->manifolds[k].points[p], b3ManifoldPoint, meshFlags );
				counts->points += 1;
			}
		}
	}
	for ( int i = 0; i < world->sensors.count; ++i )
	{
		b3Sensor* s = world->sensors.data + i;
		for ( int k = 0; k < s->overlaps2.count; ++k )
		{
			POISON_TAIL( s->overlaps2.data + k, b3Visitor, generation );
			counts->visitors += 1;
		}
	}
	for ( int i = 0; i < b3GetSolverSetCount( world ); ++i )
	{
		b3SolverSet* set = b3GetSolverSet( world, i );
		PoisonJointPadding( set->jointSims.data, set->jointSims.count, counts );
	}
	for ( int i = 0; i < B3_GRAPH_COLOR_COUNT; ++i )
	{
		b3GraphColor* color = world->constraintGraph.colors + i;
		PoisonJointPadding( color->jointSims.data, color->jointSims.count, counts );
	}
	b3HashSet* pairs = &world->broadPhase.pairSet;
	for ( uint32_t i = 0; i < pairs->capacity; ++i )
	{
		POISON_TAIL( pairs->items + i, b3SetItem, hash );
		counts->setItems += 1;
	}
}

// Every shape pairing over a hull floor and a mesh floor, and the joints whose structs have
// padding, with a body and a joint destroyed and made again part way.
static void RunFreshMemoryScene( unsigned char freshByte, float recycleDistance, b3WorldSnapshot snaps[FRESH_SNAPSHOTS],
								 PoisonCounts* counts )
{
	s_freshByte = freshByte;
	int sink = DirtyStack();

	b3WorldDef wd = b3DefaultWorldDef();
	wd.workerCount = 1;
	b3WorldId world = b3CreateWorld( &wd );
	b3World_SetContactRecycleDistance( world, recycleDistance );

	b3ShapeDef sd = b3DefaultShapeDef();
	b3BodyDef groundDef = b3DefaultBodyDef();
	groundDef.position = (b3Pos){ -10.0f, -0.5f, 0.0f };
	b3BodyId ground = b3CreateBody( world, &groundDef );
	b3BoxHull floorBox = b3MakeBoxHull( 9.0f, 0.5f, 9.0f );
	b3CreateHullShape( ground, &sd, &floorBox.base );

	b3MeshData* mesh = b3CreateGridMesh( 12, 12, 1.0f, 1, true );
	b3BodyDef meshDef = b3DefaultBodyDef();
	meshDef.position = (b3Pos){ 10.0f, 0.0f, 0.0f };
	b3BodyId meshBody = b3CreateBody( world, &meshDef );
	b3CreateMeshShape( meshBody, &sd, mesh, (b3Vec3){ 1.0f, 1.0f, 1.0f } );

	b3ShapeDef sensorDef = b3DefaultShapeDef();
	sensorDef.isSensor = true;
	sensorDef.enableSensorEvents = true;
	b3BoxHull sensorBox = b3MakeBoxHull( 8.0f, 2.0f, 8.0f );
	b3CreateHullShape( ground, &sensorDef, &sensorBox.base );
	sd.enableSensorEvents = true;

	b3BoxHull box = b3MakeBoxHull( 0.4f, 0.3f, 0.35f );
	b3Sphere sphere = { { 0.0f, 0.0f, 0.0f }, 0.35f };
	b3Capsule capsule = { { -0.3f, 0.0f, 0.0f }, { 0.3f, 0.0f, 0.0f }, 0.25f };
	b3BodyId bodies[18];
	for ( int i = 0; i < 18; ++i )
	{
		b3BodyDef bd = b3DefaultBodyDef();
		bd.type = b3_dynamicBody;
		bd.position = (b3Pos){ ( i < 9 ? -10.0f : 10.0f ) + 0.13f * (float)( i % 3 ), 0.6f + 0.62f * (float)( i % 9 ), 0.07f * (float)( i % 2 ) };
		bodies[i] = b3CreateBody( world, &bd );
		switch ( i % 3 )
		{
			case 0:
				b3CreateHullShape( bodies[i], &sd, &box.base );
				break;
			case 1:
				b3CreateSphereShape( bodies[i], &sd, &sphere );
				break;
			default:
				b3CreateCapsuleShape( bodies[i], &sd, &capsule );
				break;
		}
	}

	b3DistanceJointDef dj = b3DefaultDistanceJointDef();
	dj.base.bodyIdA = bodies[0];
	dj.base.bodyIdB = bodies[4];
	dj.length = 2.0f;
	b3JointId distance = b3CreateDistanceJoint( world, &dj );
	b3RevoluteJointDef rj = b3DefaultRevoluteJointDef();
	rj.base.bodyIdA = bodies[1];
	rj.base.bodyIdB = bodies[2];
	b3CreateRevoluteJoint( world, &rj );
	b3PrismaticJointDef pj = b3DefaultPrismaticJointDef();
	pj.base.bodyIdA = bodies[9];
	pj.base.bodyIdB = bodies[10];
	b3CreatePrismaticJoint( world, &pj );
	b3WheelJointDef wj = b3DefaultWheelJointDef();
	wj.base.bodyIdA = bodies[12];
	wj.base.bodyIdB = bodies[13];
	b3CreateWheelJoint( world, &wj );
	b3SphericalJointDef sj = b3DefaultSphericalJointDef();
	sj.base.bodyIdA = bodies[15];
	sj.base.bodyIdB = bodies[16];
	b3CreateSphericalJoint( world, &sj );

	for ( int f = 0; f < 20 * FRESH_SNAPSHOTS; ++f )
	{
		if ( f == 50 )
		{
			b3DestroyJoint( distance, true );
			b3DestroyBody( bodies[8] );
			b3BodyDef bd = b3DefaultBodyDef();
			bd.type = b3_dynamicBody;
			bd.position = (b3Pos){ -9.0f, 3.0f, 0.5f };
			bodies[8] = b3CreateBody( world, &bd );
			b3CreateCapsuleShape( bodies[8], &sd, &capsule );
			dj.base.bodyIdB = bodies[8];
			distance = b3CreateDistanceJoint( world, &dj );
		}
		sink += DirtyStack();
		b3World_Step( world, 1.0f / 60.0f, 4 );
		if ( f % 20 == 19 )
		{
			PoisonPadding( world, counts );
			sink += DirtyStack();
			snaps[f / 20] = b3World_TakeSnapshot( world );
		}
	}
	(void)sink;

	b3DestroyWorld( world );
	b3DestroyMesh( mesh );
}

// A snapshot is hashed and compared between peers, so it must hold only state: no struct
// padding or unused union bytes left from whatever the memory held before.
static int SnapshotHoldsNoStaleBytesTest( void )
{
	b3SetAllocator( FilledAlloc, FilledFree );
	// Caches kept from step to step, then rebuilt each step as rollback has them.
	const float recycleDistances[2] = { 0.05f, 0.0f };
	int stale = 0;
	for ( int mode = 0; mode < 2; ++mode )
	{
		b3WorldSnapshot a[FRESH_SNAPSHOTS], b[FRESH_SNAPSHOTS];
		PoisonCounts counts = { 0 };
		RunFreshMemoryScene( 0x11, recycleDistances[mode], a, &counts );
		RunFreshMemoryScene( 0xEE, recycleDistances[mode], b, &counts );
		if ( counts.convexCaches == 0 || counts.triangleCaches == 0 || counts.points == 0 || counts.visitors == 0 ||
			 counts.joints == 0 || counts.setItems == 0 )
		{
			printf( "  mode %d: the scene missed a padded struct (%d %d %d %d %d %d)\n", mode, counts.convexCaches,
					counts.triangleCaches, counts.points, counts.visitors, counts.joints, counts.setItems );
			stale += 1;
		}
		for ( int i = 0; i < FRESH_SNAPSHOTS; ++i )
		{
			if ( a[i].size != b[i].size )
			{
				printf( "  mode %d snapshot %d: %d and %d bytes\n", mode, i, a[i].size, b[i].size );
				stale += 1;
			}
			else
			{
				// Past the header, whose payload hash differs whenever anything does.
				int count = 0, first = -1;
				for ( int k = 24; k < a[i].size; ++k )
				{
					if ( a[i].data[k] != b[i].data[k] )
					{
						first = first < 0 ? k : first;
						count += 1;
					}
				}
				if ( count > 0 )
				{
					printf( "  mode %d snapshot %d: %d bytes differ, first at %d (%02x, %02x)\n", mode, i, count, first,
							a[i].data[first], b[i].data[first] );
					stale += 1;
				}
			}
			b3FreeSnapshot( a[i] );
			b3FreeSnapshot( b[i] );
		}
	}
	b3SetAllocator( NULL, NULL );
	ENSURE( stale == 0 );
	return 0;
}

typedef struct RecordAt
{
	int target; // the byte looked for
	int next;	// where the next record must start
	int count;
	char name[128];
} RecordAt;

static void FindRecord( const char* name, int offset, int size, void* context )
{
	RecordAt* at = context;
	if ( offset != at->next || size <= 0 )
	{
		at->next = -1;
		return;
	}
	at->next = offset + size;
	at->count += 1;
	if ( offset <= at->target && at->target < offset + size )
	{
		snprintf( at->name, sizeof( at->name ), "%s", name );
	}
}

// The records of a snapshot cover it from end to end, and the byte that differs is in the one
// named after what was changed.
static int SnapshotRecordsNameWhatDiffersTest( void )
{
	b3BodyId bodies[5];
	b3WorldId world = MakeStackedScene( bodies );
	for ( int f = 0; f < 20; ++f ) // not long enough to fall asleep
	{
		b3World_Step( world, 1.0f / 60.0f, 4 );
	}
	b3WorldSnapshot before = b3World_TakeSnapshot( world );
	b3World* w = b3GetWorldFromId( world );

	int contactId = -1;
	for ( int i = 0; i < w->contacts.count && contactId < 0; ++i )
	{
		const b3Contact* c = w->contacts.data + i;
		contactId = c->contactId == i && c->manifoldCount > 0 && c->manifolds[0].pointCount > 2 ? i : -1;
	}
	ENSURE( contactId >= 0 );
	const int bodyIndex = bodies[2].index1 - 1;
	b3Body* body = w->bodies.data + bodyIndex;
	b3SolverSet* awake = b3GetSolverSet( w, body->setIndex );
	ENSURE( awake->bodyStates.count > body->localIndex );

	float* changed[4] = {
		&w->contacts.data[contactId].manifolds[0].points[2].normalImpulse,
		&awake->bodySims.data[body->localIndex].localCenter.y,
		&awake->bodyStates.data[body->localIndex].angularVelocity.z,
		&body->sleepTime,
	};
	char expected[4][64];
	snprintf( expected[0], 64, "contact %d manifold 0 point 2.normalImpulse", contactId );
	snprintf( expected[1], 64, "body %d sim.localCenter", bodyIndex );
	snprintf( expected[2], 64, "body %d state.angularVelocity", bodyIndex );
	snprintf( expected[3], 64, "body %d.sleepTime", bodyIndex );

	for ( int k = 0; k < 4; ++k )
	{
		const float held = *changed[k];
		*changed[k] = held + 1.0f;
		b3WorldSnapshot after = b3World_TakeSnapshot( world );
		*changed[k] = held;
		ENSURE( after.size == before.size );

		RecordAt at = { 24, 0, 0, "" }; // past the header, which holds a hash of the rest
		while ( at.target < before.size && before.data[at.target] == after.data[at.target] )
		{
			at.target += 1;
		}
		ENSURE( b3VisitSnapshotRecords( after.data, after.size, FindRecord, &at ) );
		if ( strcmp( at.name, expected[k] ) != 0 )
		{
			printf( "  byte %d is in '%s', not '%s'\n", at.target, at.name, expected[k] );
		}
		ENSURE( strcmp( at.name, expected[k] ) == 0 );
		ENSURE( at.next == after.size );
		ENSURE( at.count > 100 );

		after.data[after.size - 1] ^= 0xFFu;
		at.count = 0;
		ENSURE( b3VisitSnapshotRecords( after.data, after.size, FindRecord, &at ) == false );
		ENSURE( at.count == 0 );
		b3FreeSnapshot( after );
	}

	b3FreeSnapshot( before );
	b3DestroyWorld( world );
	return 0;
}

int DiffStateTest( void )
{
	RUN_SUBTEST( SnapshotRecordsNameWhatDiffersTest );
	RUN_SUBTEST( SnapshotHoldsNoStaleBytesTest );
	RUN_SUBTEST( SaveRestoreUndoesTrialSteps );
	RUN_SUBTEST( WorldSnapshotBitExactRollbackTest );
	RUN_SUBTEST( DiffSoftConstraintBiasRolloutTest );
	return 0;
}
