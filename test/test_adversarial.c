// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "test_macros.h"

#include "box3d/box3d.h"
#include "box3d/collision.h"
#include "box3d/constants.h"
#include "box3d/math_functions.h"

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

static uint64_t s_rng = 0x9e3779b97f4a7c15ULL;

static uint64_t NextU64( void )
{
	uint64_t x = s_rng;
	x ^= x << 13;
	x ^= x >> 7;
	x ^= x << 17;
	s_rng = x;
	return x;
}

static float NextFloat01( void )
{
	return (float)( NextU64() >> 40 ) * ( 1.0f / 16777216.0f );
}

static float NextSigned( float scale )
{
	return ( 2.0f * NextFloat01() - 1.0f ) * scale;
}

static int s_assertCount = 0;

static int SuppressAssert( const char* condition, const char* fileName, int lineNumber )
{
	MAYBE_UNUSED( condition );
	MAYBE_UNUSED( fileName );
	MAYBE_UNUSED( lineNumber );
	s_assertCount += 1;
	return 0;
}

static void SuppressLog( const char* message )
{
	MAYBE_UNUSED( message );
}

static int StrictAssert( const char* condition, const char* fileName, int lineNumber )
{
	printf( "UNEXPECTED BOX3D ASSERTION: %s, %s, line %d\n", condition, fileName, lineNumber );
	return 1;
}

static void DefaultLog( const char* message )
{
	printf( "Box3D: %s\n", message );
}

static bool TreeQueryAlwaysTrue( int proxyId, uint64_t userData, void* context )
{
	MAYBE_UNUSED( proxyId );
	MAYBE_UNUSED( userData );
	int* count = (int*)context;
	*count += 1;
	return true;
}

static float TreeRayPassThrough( const b3RayCastInput* input, int proxyId, uint64_t userData, void* context )
{
	MAYBE_UNUSED( proxyId );
	MAYBE_UNUSED( userData );
	int* count = (int*)context;
	*count += 1;
	return input->maxFraction;
}

static int AdversarialHullTest( void )
{
	float nanf_val = NAN;
	float posInf = INFINITY;
	float negInf = -INFINITY;

	// Null and tiny counts
	ENSURE( b3CreateHull( NULL, 0, 8 ) == NULL );
	ENSURE( b3CreateHull( NULL, 8, 8 ) == NULL );
	ENSURE( b3CreateHull( NULL, -5, 8 ) == NULL );

	// Identical points
	b3Vec3 identical[8];
	for ( int i = 0; i < 8; ++i )
	{
		identical[i] = (b3Vec3){ 3.0f, -2.0f, 5.0f };
	}
	ENSURE( b3CreateHull( identical, 8, 8 ) == NULL );

	// Collinear points
	b3Vec3 collinear[8];
	for ( int i = 0; i < 8; ++i )
	{
		collinear[i] = (b3Vec3){ (float)i, 2.0f * (float)i, -3.0f * (float)i };
	}
	ENSURE( b3CreateHull( collinear, 8, 8 ) == NULL );

	// Coplanar points
	b3Vec3 coplanar[12];
	for ( int i = 0; i < 12; ++i )
	{
		float a = (float)i * 0.5f;
		coplanar[i] = (b3Vec3){ cosf( a ), sinf( a ), 0.0f };
	}
	ENSURE( b3CreateHull( coplanar, 12, 12 ) == NULL );

	// NaN and Inf points must be rejected cleanly
	b3Vec3 badPts[8] = {
		{ 1.0f, 1.0f, 1.0f },  { -1.0f, 1.0f, 1.0f },  { -1.0f, -1.0f, 1.0f },	{ 1.0f, -1.0f, 1.0f },
		{ 1.0f, 1.0f, -1.0f }, { -1.0f, 1.0f, -1.0f }, { -1.0f, -1.0f, -1.0f }, { nanf_val, -1.0f, -1.0f },
	};
	ENSURE( b3CreateHull( badPts, 8, 8 ) == NULL );

	badPts[7] = (b3Vec3){ posInf, 0.0f, 0.0f };
	ENSURE( b3CreateHull( badPts, 8, 8 ) == NULL );

	badPts[7] = (b3Vec3){ 0.0f, negInf, 0.0f };
	ENSURE( b3CreateHull( badPts, 8, 8 ) == NULL );

	// Extreme opposing coordinates whose difference overflows float
	b3Vec3 overflowPts[8] = {
		{ 1e38f, 1e38f, 1e38f },   { -1e38f, 1e38f, 1e38f },   { -1e38f, -1e38f, 1e38f },  { 1e38f, -1e38f, 1e38f },
		{ 1e38f, 1e38f, -1e38f },  { -1e38f, 1e38f, -1e38f },  { -1e38f, -1e38f, -1e38f }, { 1e38f, -1e38f, -1e38f },
	};
	b3HullData* overflowHull = b3CreateHull( overflowPts, 8, 8 );
	if ( overflowHull != NULL )
	{
		ENSURE( b3IsValidFloat( overflowHull->volume ) && overflowHull->volume > 0.0f );
		b3DestroyHull( overflowHull );
	}

	// Huge finite coordinates (1e15) where det/inertia products can overflow float
	b3Vec3 hugePts[8] = {
		{ 1e15f, 1e15f, 1e15f },   { -1e15f, 1e15f, 1e15f },   { -1e15f, -1e15f, 1e15f },  { 1e15f, -1e15f, 1e15f },
		{ 1e15f, 1e15f, -1e15f },  { -1e15f, 1e15f, -1e15f },  { -1e15f, -1e15f, -1e15f }, { 1e15f, -1e15f, -1e15f },
	};
	b3HullData* hugeHull = b3CreateHull( hugePts, 8, 8 );
	if ( hugeHull != NULL )
	{
		ENSURE( b3IsValidFloat( hugeHull->volume ) && hugeHull->volume > 0.0f );
		ENSURE( b3IsValidVec3( hugeHull->center ) );
		ENSURE( b3IsValidMatrix3( hugeHull->centralInertia ) );
		b3DestroyHull( hugeHull );
	}

	// Subnormal / microscopic cloud
	b3Vec3 tinyPts[8] = {
		{ 1e-20f, 1e-20f, 1e-20f },	  { -1e-20f, 1e-20f, 1e-20f },	 { -1e-20f, -1e-20f, 1e-20f },	 { 1e-20f, -1e-20f, 1e-20f },
		{ 1e-20f, 1e-20f, -1e-20f },  { -1e-20f, 1e-20f, -1e-20f },	 { -1e-20f, -1e-20f, -1e-20f }, { 1e-20f, -1e-20f, -1e-20f },
	};
	ENSURE( b3CreateHull( tinyPts, 8, 8 ) == NULL );

	// Clone/transform with extreme / invalid scale & transform
	b3BoxHull box = b3MakeBoxHull( 1.0f, 1.0f, 1.0f );
	b3Transform nanXf = { { nanf_val, 0.0f, 0.0f }, b3Quat_identity };
	ENSURE( b3CloneAndTransformHull( &box.base, nanXf, (b3Vec3){ 1.0f, 1.0f, 1.0f } ) == NULL );
	ENSURE( b3CloneAndTransformHull( &box.base, b3Transform_identity, (b3Vec3){ nanf_val, 1.0f, 1.0f } ) == NULL );
	ENSURE( b3CloneAndTransformHull( &box.base, b3Transform_identity, (b3Vec3){ posInf, 1.0f, 1.0f } ) == NULL );

	b3HullData* extremeScaled = b3CloneAndTransformHull( &box.base, b3Transform_identity, (b3Vec3){ 1e20f, 1e20f, 1e20f } );
	if ( extremeScaled != NULL )
	{
		ENSURE( b3IsValidFloat( extremeScaled->volume ) && extremeScaled->volume > 0.0f );
		b3DestroyHull( extremeScaled );
	}

	// Cylinder/Cone invalid parameters (with assert hook suppressed for negative checks)
	b3SetAssertFcn( SuppressAssert );
	b3SetLogFcn( SuppressLog );
	ENSURE( b3CreateCylinder( 0.0f, 1.0f, 0.0f, 8 ) == NULL );
	ENSURE( b3CreateCylinder( -1.0f, 1.0f, 0.0f, 8 ) == NULL );
	ENSURE( b3CreateCylinder( nanf_val, 1.0f, 0.0f, 8 ) == NULL );
	ENSURE( b3CreateCylinder( 1.0f, 1.0f, 0.0f, 2 ) == NULL );
	ENSURE( b3CreateCylinder( 1.0f, 1.0f, 0.0f, 64 ) == NULL );
	ENSURE( b3CreateCone( 0.0f, 1.0f, 1.0f, 8 ) == NULL );
	ENSURE( b3CreateCone( 1.0f, nanf_val, 1.0f, 8 ) == NULL );
	ENSURE( b3CreateCone( 1.0f, 1.0f, 1.0f, 2 ) == NULL );
	b3SetAssertFcn( StrictAssert );
	b3SetLogFcn( DefaultLog );

	// Fuzz random degenerate / jittered / near-planar / extreme-aspect clouds
	s_rng = 0x123456789abcdef0ULL;
	b3Vec3 pts[32];
	for ( int iter = 0; iter < 150; ++iter )
	{
		int n = 4 + (int)( NextU64() % 29 );
		int mode = iter % 5;
		for ( int i = 0; i < n; ++i )
		{
			if ( mode == 0 )
			{
				// Nearly coplanar
				pts[i] = (b3Vec3){ NextSigned( 10.0f ), NextSigned( 10.0f ), NextSigned( 1e-5f ) };
			}
			else if ( mode == 1 )
			{
				// Needle / extreme aspect ratio
				pts[i] = (b3Vec3){ NextSigned( 1e-4f ), NextSigned( 1e-4f ), NextSigned( 1e3f ) };
			}
			else if ( mode == 2 )
			{
				// Duplicates mixed with valid vertices
				pts[i] = ( i < 4 ) ? (b3Vec3){ NextSigned( 1.0f ), NextSigned( 1.0f ), NextSigned( 1.0f ) } : pts[i % 4];
			}
			else if ( mode == 3 )
			{
				// Large offset from origin
				pts[i] = (b3Vec3){ 1e5f + NextSigned( 2.0f ), -1e5f + NextSigned( 2.0f ), 1e5f + NextSigned( 2.0f ) };
			}
			else
			{
				// Normal random cloud
				pts[i] = (b3Vec3){ NextSigned( 5.0f ), NextSigned( 5.0f ), NextSigned( 5.0f ) };
			}
		}

		b3HullData* h = b3CreateHull( pts, n, 4 + (int)( NextU64() % 28 ) );
		if ( h != NULL )
		{
			ENSURE( h->vertexCount >= 4 && h->vertexCount <= B3_MAX_HULL_VERTICES );
			ENSURE( h->faceCount >= 4 && h->faceCount <= B3_MAX_HULL_FACES );
			ENSURE( b3IsValidFloat( h->volume ) && h->volume > 0.0f );
			ENSURE( b3IsValidVec3( h->center ) );
			b3DestroyHull( h );
		}
	}

	return 0;
}

static int AdversarialDistanceAndManifoldTest( void )
{
	b3BoxHull boxA = b3MakeBoxHull( 1.0f, 1.0f, 1.0f );
	b3BoxHull boxB = b3MakeBoxHull( 0.5f, 0.75f, 1.25f );

	// Extreme transform distances in GJK, ShapeCast, TOI, and SAT manifolds
	b3Vec3 positions[] = {
		{ 0.0f, 0.0f, 0.0f },
		{ 1e-7f, 0.0f, 0.0f },
		{ 1e6f, -1e6f, 1e6f },
		{ 1e18f, 0.0f, 0.0f },
		{ 1e30f, -1e30f, 1e30f },
	};

	b3Vec3 boxAPts[8] = {
		{ 1.0f, 1.0f, 1.0f },  { -1.0f, 1.0f, 1.0f },  { -1.0f, -1.0f, 1.0f },	{ 1.0f, -1.0f, 1.0f },
		{ 1.0f, 1.0f, -1.0f }, { -1.0f, 1.0f, -1.0f }, { -1.0f, -1.0f, -1.0f }, { 1.0f, -1.0f, -1.0f },
	};
	b3Vec3 degPts[4] = {
		{ 0.0f, 0.0f, 0.0f },
		{ 0.0f, 0.0f, 0.0f },
		{ 1.0f, 0.0f, 0.0f },
		{ 2.0f, 0.0f, 0.0f },
	};

	for ( int i = 0; i < ARRAY_COUNT( positions ); ++i )
	{
		b3DistanceInput input = { 0 };
		input.proxyA = (b3ShapeProxy){ boxAPts, 8, 0.0f };
		input.proxyB = (b3ShapeProxy){ degPts, 4, 0.0f };
		input.transform = (b3Transform){ positions[i], b3Quat_identity };
		input.useRadii = true;

		b3SimplexCache cache = { 0 };
		b3DistanceOutput out = b3ShapeDistance( &input, &cache, NULL, 0 );
		MAYBE_UNUSED( out );

		b3LocalManifoldPoint mPts[B3_MAX_MANIFOLD_POINTS];
		b3LocalManifold m = { .points = mPts, .pointCount = 0 };
		b3SATCache satCache = { 0 };
		b3CollideHulls( &m, B3_MAX_MANIFOLD_POINTS, &boxA.base, &boxB.base, input.transform, &satCache );

		b3Capsule degCap = { { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, 0.0f };
		b3SimplexCache capCache = { 0 };
		m = (b3LocalManifold){ .points = mPts, .pointCount = 0 };
		b3CollideHullAndCapsule( &m, B3_MAX_MANIFOLD_POINTS, &boxA.base, &degCap, input.transform, &capCache );

		b3Sphere zeroSphere = { { 0.0f, 0.0f, 0.0f }, 0.0f };
		b3SimplexCache sphCache = { 0 };
		m = (b3LocalManifold){ .points = mPts, .pointCount = 0 };
		b3CollideHullAndSphere( &m, B3_MAX_MANIFOLD_POINTS, &boxA.base, &zeroSphere, input.transform, &sphCache );
	}

	// NaN/Inf and empty-proxy GJK safety
	b3SetAssertFcn( SuppressAssert );
	b3SetLogFcn( SuppressLog );
	{
		b3DistanceInput bad = { 0 };
		bad.proxyA = (b3ShapeProxy){ boxAPts, 8, 0.0f };
		bad.proxyB = (b3ShapeProxy){ boxAPts, 8, 0.0f };
		bad.transform = (b3Transform){ { NAN, 0.0f, 0.0f }, b3Quat_identity };
		b3SimplexCache cache = { 0 };
		b3DistanceOutput out = b3ShapeDistance( &bad, &cache, NULL, 0 );
		ENSURE( out.distance == 0.0f );

		bad.transform = (b3Transform){ { INFINITY, 0.0f, 0.0f }, b3Quat_identity };
		cache = (b3SimplexCache){ 0 };
		out = b3ShapeDistance( &bad, &cache, NULL, 0 );
		ENSURE( out.distance == 0.0f );

		bad.proxyA.count = 0;
		bad.transform = b3Transform_identity;
		cache = (b3SimplexCache){ 0 };
		out = b3ShapeDistance( &bad, &cache, NULL, 0 );
		ENSURE( out.distance == 0.0f );
	}
	b3SetAssertFcn( StrictAssert );
	b3SetLogFcn( DefaultLog );

	return 0;
}

static int AdversarialDynamicTreeTest( void )
{
	b3DynamicTree tree = b3DynamicTree_Create( 16 );

	// Mix normal boxes and huge-coordinate boxes whose perimeter overflows float
	b3AABB boxes[12] = {
		{ { -1.0f, -1.0f, -1.0f }, { 1.0f, 1.0f, 1.0f } },
		{ { 2.0f, 2.0f, 2.0f }, { 3.0f, 3.0f, 3.0f } },
		{ { 1e20f, 1e20f, 1e20f }, { 1.001e20f, 1.001e20f, 1.001e20f } },
		{ { -1e20f, -1e20f, -1e20f }, { -0.999e20f, -0.999e20f, -0.999e20f } },
		{ { 1e25f, -1e25f, 0.0f }, { 1.1e25f, -0.9e25f, 1.0f } },
		{ { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f } },
		{ { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f } },
		{ { -1e20f, 1e20f, -1e20f }, { 1e20f, 2e20f, 1e20f } },
		{ { 5.0f, -5.0f, 5.0f }, { 6.0f, -4.0f, 6.0f } },
		{ { -1e19f, 0.0f, 0.0f }, { 1e19f, 1.0f, 1.0f } },
		{ { 1e22f, 1e22f, 1e22f }, { 2e22f, 2e22f, 2e22f } },
		{ { -10.0f, -10.0f, -10.0f }, { -9.0f, -9.0f, -9.0f } },
	};

	int proxies[12];
	for ( int i = 0; i < 12; ++i )
	{
		proxies[i] = b3DynamicTree_CreateProxy( &tree, boxes[i], 1, (uint64_t)i );
	}

	b3DynamicTree_Rebuild( &tree, true );

	int hits = 0;
	b3DynamicTree_Query( &tree, boxes[0], ~0ULL, false, TreeQueryAlwaysTrue, &hits );
	ENSURE( hits >= 1 );

	b3RayCastInput ray = { { -5.0f, 0.0f, 0.0f }, { 10.0f, 0.0f, 0.0f }, 1.0f };
	int rayHits = 0;
	b3DynamicTree_RayCast( &tree, &ray, ~0ULL, false, TreeRayPassThrough, &rayHits );

	// Zero-length ray and huge ray
	b3RayCastInput zeroRay = { { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, 1.0f };
	b3DynamicTree_RayCast( &tree, &zeroRay, ~0ULL, false, TreeRayPassThrough, &rayHits );

	b3RayCastInput hugeRay = { { -1e20f, 0.0f, 0.0f }, { 2e20f, 0.0f, 0.0f }, 1.0f };
	b3DynamicTree_RayCast( &tree, &hugeRay, ~0ULL, false, TreeRayPassThrough, &rayHits );

	for ( int i = 0; i < 12; ++i )
	{
		b3DynamicTree_DestroyProxy( &tree, proxies[i] );
	}
	b3DynamicTree_Destroy( &tree );
	return 0;
}

static int AdversarialWorldAndSolverTest( void )
{
	b3WorldDef worldDef = b3DefaultWorldDef();
	worldDef.workerCount = 1;
	b3WorldId worldId = b3CreateWorld( &worldDef );
	ENSURE( b3World_IsValid( worldId ) );

	// 1. NaN / Inf body, shape, joint, step inputs rejected safely via B3_CHECK_INPUT
	b3SetAssertFcn( SuppressAssert );
	b3SetLogFcn( SuppressLog );
	{
		b3BodyDef badBody = b3DefaultBodyDef();
		badBody.position = (b3Pos){ NAN, 0.0, 0.0 };
		ENSURE( B3_IS_NULL( b3CreateBody( worldId, &badBody ) ) );

		badBody = b3DefaultBodyDef();
		badBody.linearVelocity = (b3Vec3){ INFINITY, 0.0f, 0.0f };
		ENSURE( B3_IS_NULL( b3CreateBody( worldId, &badBody ) ) );

		badBody = b3DefaultBodyDef();
		badBody.linearDamping = -1.0f;
		ENSURE( B3_IS_NULL( b3CreateBody( worldId, &badBody ) ) );

		b3World_Step( worldId, NAN, 4 );
		b3World_Step( worldId, INFINITY, 4 );
		b3World_Step( worldId, -1.0f / 60.0f, 4 );
	}
	b3SetAssertFcn( StrictAssert );
	b3SetLogFcn( DefaultLog );

	// 2. Zero-mass dynamic body + singular inertia + gyroscopic torque + huge-mass body
	b3BodyDef bd = b3DefaultBodyDef();
	bd.type = b3_dynamicBody;
	bd.position = (b3Pos){ 0.0, 2.0, 0.0 };
	b3BodyId zeroMassBody = b3CreateBody( worldId, &bd );

	b3ShapeDef sd = b3DefaultShapeDef();
	sd.density = 0.0f;
	b3Sphere sph = { { 0.0f, 0.0f, 0.0f }, 0.5f };
	b3CreateSphereShape( zeroMassBody, &sd, &sph );

	b3MassData zeroMass = { 0 };
	b3Body_SetMassData( zeroMassBody, zeroMass );

	bd.position = (b3Pos){ 0.0, 2.2, 0.0 };
	b3BodyId hugeMassBody = b3CreateBody( worldId, &bd );
	sd.density = 1.0f;
	b3CreateSphereShape( hugeMassBody, &sd, &sph );
	b3MassData hugeMass = {
		.mass = 1e20f,
		.center = { 0.0f, 0.0f, 0.0f },
		.inertia = { { 1e20f, 0.0f, 0.0f }, { 0.0f, 1e20f, 0.0f }, { 0.0f, 0.0f, 1e20f } },
	};
	b3Body_SetMassData( hugeMassBody, hugeMass );

	// Ground static body
	b3BodyDef groundDef = b3DefaultBodyDef();
	b3BodyId groundId = b3CreateBody( worldId, &groundDef );
	b3BoxHull groundBox = b3MakeBoxHull( 50.0f, 1.0f, 50.0f );
	b3CreateHullShape( groundId, &sd, &groundBox.base );

	// 3. Extreme joint limits (zero length, equal limits, inverted limits, zero-mass bodies)
	b3DistanceJointDef dj = b3DefaultDistanceJointDef();
	dj.base.bodyIdA = groundId;
	dj.base.bodyIdB = zeroMassBody;
	dj.length = 1e-6f;
	dj.minLength = 0.0f;
	dj.maxLength = 0.0f;
	dj.enableLimit = true;
	dj.enableSpring = true;
	dj.hertz = 1e5f;
	dj.dampingRatio = 100.0f;
	b3JointId distJointId = b3CreateDistanceJoint( worldId, &dj );
	ENSURE( b3Joint_IsValid( distJointId ) );
	ENSURE( b3DistanceJoint_GetMinLength( distJointId ) <= b3DistanceJoint_GetMaxLength( distJointId ) );

	b3RevoluteJointDef rj = b3DefaultRevoluteJointDef();
	rj.base.bodyIdA = zeroMassBody;
	rj.base.bodyIdB = hugeMassBody;
	rj.enableLimit = true;
	rj.lowerAngle = 10.0f;
	rj.upperAngle = -10.0f; // inverted and out of [-pi, pi], clamped/swapped
	rj.enableMotor = true;
	rj.maxMotorTorque = 1e10f;
	rj.motorSpeed = 1e5f;
	b3JointId revJointId = b3CreateRevoluteJoint( worldId, &rj );
	ENSURE( b3Joint_IsValid( revJointId ) );

	b3PrismaticJointDef pj = b3DefaultPrismaticJointDef();
	pj.base.bodyIdA = groundId;
	pj.base.bodyIdB = hugeMassBody;
	pj.enableLimit = true;
	pj.lowerTranslation = 0.0f;
	pj.upperTranslation = 0.0f;
	pj.enableSpring = true;
	pj.hertz = 1000.0f;
	b3JointId prisJointId = b3CreatePrismaticJoint( worldId, &pj );
	ENSURE( b3Joint_IsValid( prisJointId ) );

	// 4. Extreme dt and substep counts (0, subnormal/tiny, huge, subStepCount=0/-1)
	b3World_Step( worldId, 0.0f, 4 );
	b3World_Step( worldId, 0.0f, 0 );
	b3World_Step( worldId, 1.0f / 60.0f, 0 );
	b3World_Step( worldId, 1.0f / 60.0f, -2 );
	b3World_Step( worldId, 1e-12f, 4 );
	b3World_Step( worldId, 1e-38f, 4 );
	b3World_Step( worldId, 10.0f, 4 );
	b3World_Step( worldId, 1.0f / 60.0f, 4 );

	// Verify body transforms remain finite
	ENSURE( b3IsValidPosition( b3Body_GetPosition( zeroMassBody ) ) );
	ENSURE( b3IsValidQuat( b3Body_GetRotation( zeroMassBody ) ) );
	ENSURE( b3IsValidPosition( b3Body_GetPosition( hugeMassBody ) ) );
	ENSURE( b3IsValidQuat( b3Body_GetRotation( hugeMassBody ) ) );

	// 5. Huge world coordinates body + stepping
	b3BodyDef farDef = b3DefaultBodyDef();
	farDef.type = b3_dynamicBody;
	farDef.position = (b3Pos){ 1e6, 1e6, 1e6 };
	farDef.linearVelocity = (b3Vec3){ 1e6f, -1e6f, 1e6f };
	farDef.angularVelocity = (b3Vec3){ 1e4f, -1e4f, 1e4f };
	b3BodyId farBody = b3CreateBody( worldId, &farDef );
	b3CreateSphereShape( farBody, &sd, &sph );

	for ( int i = 0; i < 10; ++i )
	{
		b3World_Step( worldId, 1.0f / 60.0f, 4 );
	}
	ENSURE( b3IsValidPosition( b3Body_GetPosition( farBody ) ) );
	ENSURE( b3IsValidQuat( b3Body_GetRotation( farBody ) ) );

	b3DestroyWorld( worldId );
	return 0;
}

int AdversarialTest( void )
{
	RUN_SUBTEST( AdversarialHullTest );
	RUN_SUBTEST( AdversarialDistanceAndManifoldTest );
	RUN_SUBTEST( AdversarialDynamicTreeTest );
	RUN_SUBTEST( AdversarialWorldAndSolverTest );
	return 0;
}
