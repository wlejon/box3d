// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "test_macros.h"

#include "box3d/box3d.h"
#include "box3d/diff.h"
#include "box3d/math_functions.h"

#include <string.h>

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

int DiffStateTest( void )
{
	RUN_SUBTEST( SaveRestoreUndoesTrialSteps );
	RUN_SUBTEST( WorldSnapshotBitExactRollbackTest );
	RUN_SUBTEST( DiffSoftConstraintBiasRolloutTest );
	return 0;
}
