import Storage from 'expo-sqlite/kv-store';

/** Small pieces of text kept on the phone, read and written at once. */
export const storage = {
  get: (key: string): string | null => Storage.getItemSync(key),
  set: (key: string, value: string): void => Storage.setItemSync(key, value),
};
