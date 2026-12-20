/** Choices that outlive the app being closed. */
import { useSyncExternalStore } from 'react';

import { LEVELS, type Level } from '@/core/bots.ts';
import { storage } from '@/state/storage';

export type Settings = { level: Level; speed: 'normal' | 'quick'; haptics: boolean; guide: boolean; names: string[]; welcomed: boolean };

const KEY = 'settings';
const DEFAULTS: Settings = { level: 'easy', speed: 'normal', haptics: true, guide: true, names: ['', '', ''], welcomed: false };

function load(): Settings {
  try {
    const saved = { ...DEFAULTS, ...JSON.parse(storage.get(KEY) ?? '{}') } as Settings;
    return LEVELS.includes(saved.level) ? saved : { ...saved, level: DEFAULTS.level };
  } catch {
    return DEFAULTS;
  }
}

let settings = load();
const listeners = new Set<() => void>();

export const getSettings = (): Settings => settings;

export function changeSettings(change: Partial<Settings>): void {
  settings = { ...settings, ...change };
  storage.set(KEY, JSON.stringify(settings));
  for (const listener of listeners) listener();
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export const useSettings = (): Settings => useSyncExternalStore(subscribe, getSettings);
