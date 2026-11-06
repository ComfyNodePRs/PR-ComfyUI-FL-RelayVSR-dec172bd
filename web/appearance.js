import { app } from "../../scripts/app.js";

app.registerExtension({
    name: "FL-RelayVSR.appearance",
    nodeCreated(node) {
        if (node.comfyClass.startsWith("FLRelayVSR")) {
            node.color = "#16727c";
            node.bgcolor = "#4F0074";
        }
    },
});
