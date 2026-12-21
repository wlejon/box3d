// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "test_macros.h"

#include "box3d/box3d.h"
#include "box3d/diff.h"
#include "box3d/math_functions.h"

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

int DiffStateTest( void )
{
	RUN_SUBTEST( SaveRestoreUndoesTrialSteps );
	return 0;
}
