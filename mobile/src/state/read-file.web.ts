/** For the browser preview. */
export const readFile = async (uri: string): Promise<ArrayBuffer> => (await fetch(uri)).arrayBuffer();
