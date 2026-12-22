// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#pragma once

#include "recording.h"
#include "replay.h"

#include "box3d/box3d.h"

#include <stdbool.h>
#include <stdint.h>

typedef struct b3World b3World;

// Serialize the live world into buf, interning shape geometry into rec->registry.
// On success buf holds a self-contained snapshot image. Returns the byte count.
int b3SerializeWorld( b3World* world, b3RecBuffer* buf, b3Recording* rec );

#define B3_SNAP_NAME_LENGTH 96

// Listens to b3SerializeWorld, which names each record as it starts to write it. A record runs
// to the start of the next one.
typedef struct b3SnapTrace
{
	b3SnapshotRecordFcn* fcn;
	void* context;
	int baseOffset; // of the image within the whole snapshot
	int start;
	char name[B3_SNAP_NAME_LENGTH];
} b3SnapTrace;

// Report the record being written, which ends here
void b3SnapTraceClose( b3SnapTrace* trace, int end );

// Overwrite a freshly-created (shell) world with the simulation state held in the
// snapshot image [data, size). Geometry references are resolved via the shared
// registry slots in rdr. Returns false on a corrupt or incompatible image.
bool b3DeserializeIntoShell( const uint8_t* data, int size, b3World* world, b3RecReader* rdr );

// Validate inner BNS3 snapshot header (magic, version, precision, struct layout hash)
// without modifying any world.
bool b3ValidateSnapshotHeader( const uint8_t* data, int size );

// Free geometry registry slots retained on a world by b3World_RestoreSnapshot.
void b3FreeWorldSnapshotGeo( b3World* world );
