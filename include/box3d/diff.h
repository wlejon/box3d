// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT
//
// Gradients through one Box3D step.
//
// b3DiffCaptureStep runs a real b3World_Step and records what the gradient needs: each
// traced body's state before and after, and the constraints that acted during the step
// (contact points that carried normal impulse in the final sub-step, per-manifold friction
// classified as sticking or sliding, and rigid joints).
//
// b3DiffBackwardStep differentiates a linear model of that step, unrolled over the same
// sub-steps Box3D takes:
//   v  <- damping * v + h * (invMass * force + gravity)      (Box3D's velocity integration,
//                                                           with its implicit gyroscopic step)
//   v  <- P v                                               (active constraints, see below)
//   c  <- c + h * vs, q <- normalize(q + 0.5 h (ws, 0) q)    (Box3D's position integration)
// where (vs, ws) = the soft solve's velocity, before the relax pass: P with each row's
// removal scaled by its massScale.
//   x  <- x - M^-1 D^T (J M^-1 D^T)^-1 G J dx                 (soft position correction)
// where G holds each row's per-sub-step correction rate from its softness, as Box3D's
// biased solve moves positions before the relax pass removes the bias velocity.
// P removes the velocity each active row forbids. Normal rows, joint rows, sticking
// friction rows and twist friction rows are equalities (J v = 0). A sliding manifold's
// friction is mu times each normal impulse along the slip direction, so those normal rows
// push along (n - mu * slip): P = I - M^-1 D^T (J M^-1 D^T)^-1 J with D = J except on those
// rows. The slip direction turns toward a push across it, which acts as a damper across
// the slip, applied just before P.
//
// What the model holds fixed, so the gradient ignores it: which constraints are active,
// contact points, normals, joint frames and world inertia (taken at the start of the step);
// warm starting and the contact push-out speed limit; a contact lifting off (a body moved
// away from a surface falls back, which this linear model does not see), restitution,
// rolling resistance, speed clamps, joint limits, motors and springs. Bodies that are not traced are
// treated as immovable. Joint types without a rigid model here (wheel, motor, parallel,
// mover, pogo, motion lock, tire, and spring-enabled distance joints) are left out and
// counted in unmodeledJointCount.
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
	float invIWorld[9];	  // row-major world inverse inertia at the start of the step
	float localCenter[3]; // centre of mass in body coordinates
	float inertiaLocal[9]; // row-major, about the centre of mass
	bool gyroscopic;	   // Box3D applies implicit gyroscopic torque (anisotropic inertia)
	float linearDamping;
	float angularDamping;
	float gravityScale;
	float force[3];	 // applied for the step
	float torque[3];
	float pos0[3]; // body origin
	float quat0[4]; // x, y, z, w
	float linVel0[3]; // centre of mass velocity
	float angVel0[3];
	float pos1[3];
	float quat1[4];
	float linVel1[3];
	float angVel1[3];
} b3DiffBodyState;

/// Row participation flags for Box3D's ordered soft-solve / relax stages.
enum b3DiffRowFlags
{
	b3_diffRowSolve = 1u << 0,
	b3_diffRowRelax = 1u << 1,
	b3_diffRowCoupleInSolve = 1u << 2,
	b3_diffRowWarmStart = 1u << 3,
};

/// One velocity constraint row between two traced bodies (index -1: untraced or static).
/// The row is J v = linA.vA + angA.wA + linB.vB + angB.wB. `couple*` hold the D row for a
/// sliding contact's normal row (J plus the friction it brings); otherwise they equal J.
typedef struct b3DiffRow
{
	int bodyA;
	int bodyB;
	float linA[3], angA[3], linB[3], angB[3];
	float coupleLinA[3], coupleAngA[3], coupleLinB[3], coupleAngB[3];
	/// Fraction of this row's position error Box3D's soft solve removes per sub-step
	/// (h * massScale * biasRate of the row's softness); 0 for friction rows.
	float positionRate;
	/// Softness biasRate (omega / a1) applied to position error C(x) in the biased solve.
	float biasRate;
	/// massScale of the row's softness (1 for rigid rows): the biased solve removes only this
	/// share of the row's velocity before positions move; the relax pass removes the rest.
	float massScale;
	/// Dampers only: impulse per unit of row velocity (the turn of sliding friction).
	float damping;
	/// Sequential Gauss-Seidel block id: rows sharing `blockId` are solved together as one
	/// coupled 1x1, 2x2, or 3x3 block; distinct blocks run in ascending order.
	int blockId;
	/// Bitmask of `b3DiffRowFlags`.
	uint8_t flags;
	/// Stable per-constraint row identity used to carry warm-start impulse adjoints across steps.
	uint64_t key;
} b3DiffRow;

/// One sliding contact manifold whose tangential friction impulse equals
/// `-mu * sum(normalImpulse)` along the slip direction `J_slip`, applied in Relax and
/// warm-started across sub-steps/steps.
typedef struct b3DiffSlideManifold
{
	int bodyA;
	int bodyB;
	int normalStart;
	int normalCount;
	float mu;
	float slipLinA[3], slipAngA[3], slipLinB[3], slipAngB[3];
	uint64_t key;
} b3DiffSlideManifold;

typedef struct b3DiffStepTrace
{
	float dt;
	int subStepCount;
	float gravity[3];
	int bodyCount;
	b3DiffBodyState* bodies;
	int rowCount;
	int rowCapacity;
	b3DiffRow* rows;
	/// Rows applied as implicit dampers before the projection, one per sliding manifold:
	/// u <- u - M^-1 J^T (c / (1 + c J M^-1 J^T)) J u, c = damping.
	int damperCount;
	int damperCapacity;
	b3DiffRow* dampers;
	/// Sliding manifolds whose total normal impulse drives tangential Coulomb friction.
	int slideCount;
	int slideCapacity;
	b3DiffSlideManifold* slides;
	int contactPointCount;	  // active normal rows
	int stickingManifoldCount;
	int slidingManifoldCount;
	int jointCount;			  // joints with a rigid model
	int unmodeledJointCount;  // joints touching traced bodies with no model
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

/// Applies optional constant forces and torques (3 * bodyCount each, to dynamic bodies),
/// steps the world with b3World_Step(dt, subStepCount), and records the trace. Invalid
/// body ids are kept in place as immovable entries.
B3_API void b3DiffCaptureStep( b3WorldId worldId, const b3BodyId* bodyIds, int bodyCount, float dt, int subStepCount,
							   const float* forcesOpt, const float* torquesOpt, b3DiffStepTrace* traceOut );

/// Reverse pass through one captured step. `gradsInOut` (bodyCount entries) holds dL/d(state
/// after) on entry and dL/d(state before) on return. dForcesOut and dTorquesOut, when given,
/// are accumulated into (3 * bodyCount each). `reg` is added to the constraint system's
/// diagonal, relative to its largest entry (1e-6 when <= 0).
B3_API void b3DiffBackwardStep( const b3DiffStepTrace* trace, float reg, b3DiffBodyGrad* gradsInOut,
								float* dForcesOut, float* dTorquesOut );

/// Reverse pass through a sequence of `stepCount` consecutive captured steps (`traces[0..stepCount-1]`),
/// carrying warm-start constraint impulse adjoints across step boundaries by stable row key.
B3_API void b3DiffBackwardRollout( const b3DiffStepTrace* const* traces, int stepCount, float reg,
								   b3DiffBodyGrad* gradsInOut, float* dForcesOut, float* dTorquesOut );

/// Dense analytical Jacobian of one captured Box3D step over the 13*bodyCount state
/// [pos(3), quat(4), linVel(3), angVel(3)] per body:
///   AOut:       row-major (13*B) x (13*B), d(state1)/d(state0) (optional, may be NULL)
///   BForceOut:  row-major (13*B) x (3*B),  d(state1)/d(force)  (optional, may be NULL)
///   BTorqueOut: row-major (13*B) x (3*B),  d(state1)/d(torque) (optional, may be NULL)
B3_API void b3DiffStepJacobian( const b3DiffStepTrace* trace, float reg,
								double* AOut, double* BForceOut, double* BTorqueOut );

/// The motion state of every body in a world, saved so the world can be stepped to try
/// something (an MPC rollout through b3DiffCaptureStep) and then put back.
typedef struct b3DiffWorldState b3DiffWorldState;

/// Saves each non-static, enabled body's transform, velocities, the force and torque
/// waiting for the next step, its sleep timer and whether it is awake. Returns NULL if
/// the world is locked or memory runs out. Free it with b3DiffWorldState_Destroy.
B3_API b3DiffWorldState* b3DiffSaveWorldState( b3WorldId worldId );

/// Puts every saved body that still exists back as it was saved. Bodies created since are
/// left as they are. Contact and joint warm-starting impulses are not part of the state:
/// the next step starts from those the last step left.
B3_API void b3DiffRestoreWorldState( const b3DiffWorldState* state );

B3_API void b3DiffWorldState_Destroy( b3DiffWorldState* state );

#ifdef __cplusplus
}
#endif
