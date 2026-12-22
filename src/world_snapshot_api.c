// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

// Standalone self-contained live world snapshot & in-place restore API:
//   b3World_TakeSnapshot / b3FreeSnapshot / b3World_RestoreSnapshot

#include "world_snapshot.h"

#include "core.h"
#include "physics_world.h"
#include "recording.h"
#include "replay.h"

#include "box3d/box3d.h"

#include <stdint.h>
#include <string.h>

#define B3_WORLD_SNAP_MAGIC 0x53573342u // 'B3WS'
#define B3_WORLD_SNAP_VERSION 1u

typedef struct b3StandaloneSnapHeader
{
	uint32_t magic;
	uint32_t version;
	uint32_t snapSize;
	uint32_t regSize;
	uint64_t payloadHash;
} b3StandaloneSnapHeader;

static uint64_t b3Fnv1a64( const uint8_t* data, int size )
{
	uint64_t h = 14695981039346656037ull;
	for ( int i = 0; i < size; ++i )
	{
		h ^= (uint64_t)data[i];
		h *= 1099511628211ull;
	}
	return h;
}

void b3FreeWorldSnapshotGeo( b3World* world )
{
	if ( world == NULL || world->snapshotGeoSlots == NULL )
	{
		return;
	}
	b3RecFreeSlots( (b3RegistrySlot*)world->snapshotGeoSlots, world->snapshotGeoSlotCount );
	world->snapshotGeoSlots = NULL;
	world->snapshotGeoSlotCount = 0;
}

b3WorldSnapshot b3World_TakeSnapshot( b3WorldId worldId )
{
	b3WorldSnapshot out = { NULL, 0 };
	b3World* world = b3GetUnlockedWorldFromId( worldId );
	if ( world == NULL )
	{
		return out;
	}

	b3Recording* rec = b3CreateRecording( 0 );
	if ( rec == NULL )
	{
		return out;
	}

	b3RecBuffer snapBuf = { 0 };
	int snapSize = b3SerializeWorld( world, &snapBuf, rec );

	int regStart = rec->buffer.size;
	b3RecWriteRegistry( rec );
	int regSize = rec->buffer.size - regStart;

	int totalSize = (int)sizeof( b3StandaloneSnapHeader ) + snapSize + regSize;
	uint8_t* bytes = (uint8_t*)b3Alloc( (size_t)totalSize );
	if ( bytes != NULL )
	{
		uint8_t* payload = bytes + sizeof( b3StandaloneSnapHeader );
		if ( snapSize > 0 )
		{
			memcpy( payload, snapBuf.data, (size_t)snapSize );
		}
		if ( regSize > 0 )
		{
			memcpy( payload + snapSize, rec->buffer.data + regStart, (size_t)regSize );
		}

		b3StandaloneSnapHeader hdr;
		hdr.magic = B3_WORLD_SNAP_MAGIC;
		hdr.version = B3_WORLD_SNAP_VERSION;
		hdr.snapSize = (uint32_t)snapSize;
		hdr.regSize = (uint32_t)regSize;
		hdr.payloadHash = b3Fnv1a64( payload, snapSize + regSize );
		memcpy( bytes, &hdr, sizeof( hdr ) );

		out.data = bytes;
		out.size = totalSize;
	}

	b3RecBufFree( &snapBuf );
	b3DestroyRecording( rec );
	return out;
}

void b3FreeSnapshot( b3WorldSnapshot snapshot )
{
	if ( snapshot.data != NULL && snapshot.size > 0 )
	{
		b3Free( snapshot.data, (size_t)snapshot.size );
	}
}

bool b3World_RestoreSnapshot( b3WorldId worldId, const uint8_t* data, int size )
{
	b3World* world = b3GetUnlockedWorldFromId( worldId );
	if ( world == NULL || data == NULL || size < (int)sizeof( b3StandaloneSnapHeader ) )
	{
		return false;
	}

	b3StandaloneSnapHeader hdr;
	memcpy( &hdr, data, sizeof( hdr ) );
	if ( hdr.magic != B3_WORLD_SNAP_MAGIC || hdr.version != B3_WORLD_SNAP_VERSION )
	{
		return false;
	}

	const int headerSize = (int)sizeof( b3StandaloneSnapHeader );
	const int64_t expectedSize = (int64_t)headerSize + (int64_t)hdr.snapSize + (int64_t)hdr.regSize;
	if ( expectedSize != (int64_t)size )
	{
		return false;
	}

	const uint8_t* payload = data + headerSize;
	const int payloadSize = (int)( hdr.snapSize + hdr.regSize );
	if ( b3Fnv1a64( payload, payloadSize ) != hdr.payloadHash )
	{
		return false;
	}

	if ( !b3ValidateSnapshotHeader( payload, (int)hdr.snapSize ) )
	{
		return false;
	}

	// Load and validate geometry registry BEFORE mutating the live world.
	b3RecReader rdr;
	memset( &rdr, 0, sizeof( rdr ) );
	rdr.data = data;
	rdr.size = size;
	rdr.replayWorldId = worldId;
	rdr.ok = true;

	const uint64_t regOffset = (uint64_t)headerSize + (uint64_t)hdr.snapSize;
	if ( !b3RecLoadSlots( &rdr, data, size, regOffset, (uint64_t)hdr.regSize ) )
	{
		b3RecFreeSlots( rdr.slots, rdr.slotCount );
		return false;
	}

	if ( !b3DeserializeIntoShell( payload, (int)hdr.snapSize, world, &rdr ) )
	{
		b3RecFreeSlots( rdr.slots, rdr.slotCount );
		return false;
	}

	// Clear transient per-step event queues from any rolled-back future.
	b3Array_Clear( world->bodyMoveEvents );
	b3Array_Clear( world->sensorBeginEvents );
	b3Array_Clear( world->sensorEndEvents[0] );
	b3Array_Clear( world->sensorEndEvents[1] );
	b3Array_Clear( world->contactBeginEvents );
	b3Array_Clear( world->contactEndEvents[0] );
	b3Array_Clear( world->contactEndEvents[1] );
	b3Array_Clear( world->contactHitEvents );
	b3Array_Clear( world->jointEvents );

	// Swap retained geometry blobs AFTER restore completes so nothing dangles.
	b3RegistrySlot* oldSlots = (b3RegistrySlot*)world->snapshotGeoSlots;
	int oldSlotCount = world->snapshotGeoSlotCount;
	world->snapshotGeoSlots = rdr.slots;
	world->snapshotGeoSlotCount = rdr.slotCount;
	b3RecFreeSlots( oldSlots, oldSlotCount );

	return true;
}

bool b3VisitSnapshotRecords( const uint8_t* data, int size, b3SnapshotRecordFcn* fcn, void* context )
{
	if ( data == NULL || fcn == NULL )
	{
		return false;
	}

	b3WorldDef def = b3DefaultWorldDef();
	b3WorldId worldId = b3CreateWorld( &def );
	if ( b3World_RestoreSnapshot( worldId, data, size ) == false )
	{
		if ( b3World_IsValid( worldId ) )
		{
			b3DestroyWorld( worldId );
		}
		return false;
	}

	b3StandaloneSnapHeader hdr;
	memcpy( &hdr, data, sizeof( hdr ) );
	const int imageOffset = (int)sizeof( hdr );
	const int imageSize = (int)hdr.snapSize;

	// Written once in silence: only an image that comes out the same tells where the records of this one are.
	b3World* world = b3GetWorldFromId( worldId );
	b3Recording* rec = b3CreateRecording( 0 );
	b3RecBuffer buf = { 0 };
	bool same = rec != NULL && b3SerializeWorld( world, &buf, rec ) == imageSize &&
				memcmp( buf.data, data + imageOffset, (size_t)imageSize ) == 0;
	if ( same )
	{
		fcn( "snapshot header", 0, imageOffset, context );
		b3SnapTrace trace = { 0 };
		trace.fcn = fcn;
		trace.context = context;
		trace.baseOffset = imageOffset;
		buf.size = 0;
		buf.trace = &trace;
		b3SerializeWorld( world, &buf, rec );
		b3SnapTraceClose( &trace, buf.size );
		if ( hdr.regSize > 0 )
		{
			fcn( "shape geometry", imageOffset + imageSize, (int)hdr.regSize, context );
		}
	}

	b3RecBufFree( &buf );
	if ( rec != NULL )
	{
		b3DestroyRecording( rec );
	}
	b3DestroyWorld( worldId );
	return same;
}
