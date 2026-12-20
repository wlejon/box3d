// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT
//
// Differentiable Box3D active-set implicit KKT/LCP adjoint extension.
// Captures pre/post body kinematics, active contact manifolds, and active bilateral
// joints around a real `b3World_Step`, and computes exact reverse-mode gradients
// wrt initial body pose/velocity and applied forces/torques.
#pragma once

#include "base.h"
#include "id.h"
#include "types.h"

#ifdef __cplusplus
extern "C"
{
#endif

typedef struct b3DiffBodyState
{
	b3BodyId bodyId;
	bool isDynamic;
	float invMass;
	float invIWorld[9]; // row-major 3x3 world inverse inertia tensor
	float linearDamping;
	float angularDamping;
	float gravityScale;
	float pos0[3];
	float quat0[4]; // x, y, z, w
	float linVel0[3];
	float angVel0[3];
	float pos1[3];
	float quat1[4]; // x, y, z, w
	float linVel1[3];
	float angVel1[3];
} b3DiffBodyState;

typedef struct b3DiffContact
{
	int bodyA; // index in trace->bodies, or -1 if static/untraced
	int bodyB; // index in trace->bodies, or -1 if static/untraced
	float rA[3];
	float rB[3];
	float normal[3];
	float tangent1[3];
	float tangent2[3];
	float normalImpulse;
	float frictionImpulse1;
	float frictionImpulse2;
	float friction;
	float restitution;
	float separation;
} b3DiffContact;

typedef struct b3DiffJoint
{
	int bodyA; // index in trace->bodies, or -1 if static/untraced
	int bodyB; // index in trace->bodies, or -1 if static/untraced
	b3JointType type;
	float rA[3];
	float rB[3];
	float axis[3];
} b3DiffJoint;

typedef struct b3DiffStepTrace
{
	float dt;
	int subStepCount;
	float gravity[3];
	int bodyCount;
	b3DiffBodyState* bodies;
	int contactCount;
	int contactCapacity;
	b3DiffContact* contacts;
	int jointCount;
	int jointCapacity;
	b3DiffJoint* joints;
} b3DiffStepTrace;

typedef struct b3DiffBodyGrad
{
	float dPos[3];
	float dQuat[4];
	float dLinVel[3];
	float dAngVel[3];
} b3DiffBodyGrad;

B3_API void b3DiffStepTrace_Init( b3DiffStepTrace* trace );
B3_API void b3DiffStepTrace_Destroy( b3DiffStepTrace* trace );

/// Captures pre-step body states, applies optional per-body constant forces (3*bodyCount)
/// and torques (3*bodyCount), steps the real Box3D world, and records post-step states,
/// active contact manifolds, and active bilateral joints.
B3_API void b3DiffCaptureStep( b3WorldId worldId, const b3BodyId* bodyIds, int bodyCount,
	float dt, int subStepCount, const float* forcesOpt, const float* torquesOpt,
	b3DiffStepTrace* traceOut );

/// Reverse-mode implicit KKT/LCP adjoint pass through one captured Box3D step.
/// `gradsInOut` (length `trace->bodyCount`) holds incoming `dL/d(state1)` on entry
/// and is overwritten with outgoing `dL/d(state0)` on return.
/// If non-NULL, `dForcesOut` / `dTorquesOut` (length `3*bodyCount`) accumulate
/// `dL/d(force)` and `dL/d(torque)`.
B3_API void b3DiffBackwardStep( const b3DiffStepTrace* trace, float reg,
	b3DiffBodyGrad* gradsInOut, float* dForcesOut, float* dTorquesOut );

#ifdef __cplusplus
}
#endif
