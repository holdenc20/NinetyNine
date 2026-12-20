/** The one match in progress. It is saved after every move, so closing the app loses nothing. */
import { useSyncExternalStore } from 'react';

import { PACES, parseSaved, Table, type SavedTable, type Seat } from '@/core/table.ts';
import { getNetwork } from '@/state/network';
import { getSettings } from '@/state/settings';
import { storage } from '@/state/storage';

const KEY = 'table';
let table: Table | null = null;

function open(options: { seats: Seat[]; saved?: SavedTable }): Table {
  table?.stop();
  table = new Table({
    ...options,
    network: getNetwork(),
    pace: PACES[getSettings().speed],
    onSave: (saved) => storage.set(KEY, JSON.stringify(saved)),
  });
  return table;
}

export const startTable = (seats: Seat[]): Table => open({ seats });

/** The match to carry on with, if one was left unfinished. */
export function savedTable(): SavedTable | null {
  return parseSaved(storage.get(KEY), getNetwork());
}

/** The open match, or the saved one if the app was closed since. */
export function currentTable(): Table | null {
  if (table) return table;
  const saved = savedTable();
  return saved && open({ seats: saved.seats, saved });
}

/** Leave the table. Carrying on later starts from the save. */
export function leaveTable(): void {
  table?.stop();
  table = null;
}

export const useSnapshot = (t: Table) => useSyncExternalStore(t.subscribe, t.getSnapshot);
