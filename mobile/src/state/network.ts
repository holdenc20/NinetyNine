import { Asset } from 'expo-asset';

import { Network } from '@/core/learned.ts';
import { readFile } from '@/state/read-file';

let network: Network | null = null;

/** Read the learned player's network. Called once, while the splash screen is up. */
export async function loadNetwork(): Promise<void> {
  // eslint-disable-next-line @typescript-eslint/no-require-imports
  const asset = await Asset.fromModule(require('@/assets/learned.bin') as number).downloadAsync();
  if (!asset.localUri) throw new Error('The learned player is missing from this build.');
  network = new Network(await readFile(asset.localUri));
}

export const getNetwork = (): Network | null => network;
