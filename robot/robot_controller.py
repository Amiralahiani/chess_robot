class RobotController:
    """
    Robot execution stub.
    Replace `execute` internals with your serial/HTTP commands to the real arm.
    """

    def __init__(self, enabled=False, dry_run=True):
        self.enabled = enabled
        self.dry_run = dry_run

    def _step_to_text(self, step):
        op = step.get("op")
        if op == "remove":
            return f"remove {step.get('from')} -> {step.get('to')}"
        if op == "move":
            return f"move {step.get('from')} -> {step.get('to')}"
        if op == "promote":
            return f"promote {step.get('square')} -> {step.get('piece')}"
        return str(step)

    def execute(self, action):
        steps = action.get("steps", [])
        prefix = "ROBOT DRY-RUN" if self.dry_run or not self.enabled else "ROBOT"
        print(f"{prefix}: execute {action.get('uci')} [{action.get('type')}]")
        for idx, step in enumerate(steps, start=1):
            print(f"{prefix}: step {idx}/{len(steps)} - {self._step_to_text(step)}")

        if self.dry_run or not self.enabled:
            return True, "Robot sequence simulated."

        return False, "Robot hardware mode not implemented yet. Keep dry-run=True for now."
