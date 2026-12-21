// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

// Save and restore the motion state of every body in a world, so a caller can step
// the world to try something (an MPC rollout) and put it back as it was.

#include "body.h"
#include "physics_world.h"

#include "box3d/box3d.h"
#include "box3d/diff.h"

#include <stdlib.h>

typedef struct b3DiffSavedBody
{
	b3BodyId id;
	b3WorldTransform transform;
	b3Vec3 linearVelocity;
	b3Vec3 angularVelocity;
	b3Vec3 force;
	b3Vec3 torque;
	float sleepTime;
	bool awake;
} b3DiffSavedBody;

struct b3DiffWorldState
{
	b3WorldId worldId;
	int bodyCount;
	b3DiffSavedBody* bodies;
};

b3DiffWorldState* b3DiffSaveWorldState( b3WorldId worldId )
{
	b3World* world = b3GetUnlockedWorldFromId( worldId );
	if ( world == NULL )
	{
		return NULL;
	}

	b3DiffWorldState* state = (b3DiffWorldState*)calloc( 1, sizeof( b3DiffWorldState ) );
	if ( state == NULL )
	{
		return NULL;
	}
	state->worldId = worldId;

	const int slotCount = world->bodies.count;
	state->bodies = slotCount > 0 ? (b3DiffSavedBody*)calloc( (size_t)slotCount, sizeof( b3DiffSavedBody ) ) : NULL;
	if ( slotCount > 0 && state->bodies == NULL )
	{
		free( state );
		return NULL;
	}

	for ( int i = 0; i < slotCount; ++i )
	{
		b3Body* body = b3Array_Get( world->bodies, i );
		// A free slot, a static body (it never moves) and a disabled body (it is not simulated) keep nothing.
		if ( body->id == B3_NULL_INDEX || body->setIndex == B3_NULL_INDEX || body->setIndex == b3_staticSet ||
			 body->setIndex == b3_disabledSet )
		{
			continue;
		}
		b3DiffSavedBody* s = state->bodies + state->bodyCount++;
		s->id = b3MakeBodyId( world, i );
		b3BodySim* sim = b3GetBodySim( world, body );
		s->transform = sim->transform;
		s->force = sim->force;
		s->torque = sim->torque;
		s->linearVelocity = b3Body_GetLinearVelocity( s->id );
		s->angularVelocity = b3Body_GetAngularVelocity( s->id );
		s->sleepTime = body->sleepTime;
		s->awake = body->setIndex == b3_awakeSet;
	}
	return state;
}

void b3DiffRestoreWorldState( const b3DiffWorldState* state )
{
	if ( state == NULL )
	{
		return;
	}
	b3World* world = b3GetUnlockedWorldFromId( state->worldId );
	if ( world == NULL )
	{
		return;
	}

	// Poses and velocities first: setting them can wake a body.
	for ( int i = 0; i < state->bodyCount; ++i )
	{
		const b3DiffSavedBody* s = state->bodies + i;
		if ( b3Body_IsValid( s->id ) == false )
		{
			continue;
		}
		b3Body_SetTransform( s->id, s->transform.p, s->transform.q );
		b3Body_SetLinearVelocity( s->id, s->linearVelocity );
		b3Body_SetAngularVelocity( s->id, s->angularVelocity );
	}

	// Then what slept is put back to sleep, and what was awake is woken. Sleep goes by
	// island: when the trial steps joined a sleeping body's island to an awake one, the
	// wake pass comes last, so that island stays awake (it only simulates; it is never wrong).
	for ( int i = 0; i < state->bodyCount; ++i )
	{
		const b3DiffSavedBody* s = state->bodies + i;
		if ( b3Body_IsValid( s->id ) && s->awake == false )
		{
			b3Body_SetAwake( s->id, false );
		}
	}
	for ( int i = 0; i < state->bodyCount; ++i )
	{
		const b3DiffSavedBody* s = state->bodies + i;
		if ( b3Body_IsValid( s->id ) && s->awake )
		{
			b3Body_SetAwake( s->id, true );
		}
	}

	// Last the forces waiting for the next step and the sleep timers, once every body
	// is in the solver set it will stay in.
	for ( int i = 0; i < state->bodyCount; ++i )
	{
		const b3DiffSavedBody* s = state->bodies + i;
		if ( b3Body_IsValid( s->id ) == false )
		{
			continue;
		}
		b3Body* body = b3GetBodyFullId( world, s->id );
		if ( body->setIndex == B3_NULL_INDEX || body->setIndex == b3_staticSet || body->setIndex == b3_disabledSet )
		{
			continue;
		}
		b3BodySim* sim = b3GetBodySim( world, body );
		sim->force = s->force;
		sim->torque = s->torque;
		body->sleepTime = s->sleepTime;
	}
}

void b3DiffWorldState_Destroy( b3DiffWorldState* state )
{
	if ( state == NULL )
	{
		return;
	}
	free( state->bodies );
	free( state );
}
