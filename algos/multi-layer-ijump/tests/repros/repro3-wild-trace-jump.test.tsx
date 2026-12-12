import { expect, test } from "bun:test"
import { MultilayerIjump } from "algos/multi-layer-ijump/MultilayerIjump"
import { getDebugSvg } from "algos/infinite-grid-ijump-astar/tests/fixtures/get-debug-svg"

const input = {
  layerCount: 2,
  minTraceWidth: 0.15,
  bounds: {
    minX: -8,
    maxX: 8,
    minY: -6,
    maxY: 6,
  },
  obstacles: [
    {
      type: "rect",
      layers: ["top"],
      center: { x: 0.329856, y: -0.21715040000000002 },
      width: 2.95473,
      height: 2.8429574000000004,
      connectedTo: ["block"],
    },
    {
      type: "rect",
      layers: ["top"],
      center: { x: 6.2324079999999995, y: -0.24655000000000005 },
      width: 2.270124,
      height: 0.733686,
      connectedTo: ["o0"],
    },
    {
      type: "rect",
      layers: ["top"],
      center: { x: 1.186598, y: 1.7851300000000005 },
      width: 2.568764,
      height: 2.55739,
      connectedTo: ["o1"],
    },
    {
      type: "rect",
      layers: ["top"],
      center: { x: 4.293058, y: -1.0955500000000002 },
      width: 1.9106739999999998,
      height: 1.35011,
      connectedTo: ["o2"],
    },
    {
      type: "rect",
      layers: ["top"],
      center: { x: 1.0465140000000002, y: -0.8119399999999999 },
      width: 1.4108619999999998,
      height: 1.833818,
      connectedTo: ["o3"],
    },
    {
      type: "rect",
      layers: ["top"],
      center: { x: -1.6102099999999995, y: -2.43468 },
      width: 2.03136,
      height: 1.867724,
      connectedTo: ["o4"],
    },
    {
      type: "rect",
      layers: ["top"],
      center: { x: 4.662056, y: 3.8788300000000007 },
      width: 1.814514,
      height: 1.294738,
      connectedTo: ["o5"],
    },
  ],
  connections: [
    {
      name: "n1",
      pointsToConnect: [
        { x: -6, y: -0.10934639999999997, layer: "top", layers: ["top"] },
        { x: 6, y: -0.8160684, layer: "top", layers: ["top"] },
      ],
    },
  ],
}

test("repro3 wild trace jump stays within board bounds", () => {
  const autorouter = new MultilayerIjump({
    input: input as any,
    OBSTACLE_MARGIN: 0.2,
    MAX_ITERATIONS: 1200,
    VIA_COST: 2,
    debug: true,
  })

  const solution = autorouter.solveAndMapToTraces()
  expect(solution).toHaveLength(1)

  const wirePoints = solution[0].route.filter(
    (routeStep): routeStep is Extract<typeof routeStep, { route_type: "wire" }> =>
      routeStep.route_type === "wire",
  )

  for (const point of wirePoints) {
    expect(point.x).toBeGreaterThanOrEqual(input.bounds.minX)
    expect(point.x).toBeLessThanOrEqual(input.bounds.maxX)
    expect(point.y).toBeGreaterThanOrEqual(input.bounds.minY)
    expect(point.y).toBeLessThanOrEqual(input.bounds.maxY)
  }

  expect(
    getDebugSvg({
      inputCircuitJson: [],
      autorouter,
      solution,
      rowHeight: 7,
      colWidth: 20,
      colCount: 6,
    }),
  ).toMatchSvgSnapshot(import.meta.path)
})
