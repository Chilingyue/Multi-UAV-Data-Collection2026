import random
from env.config import (
    DEFAULT_GD_DATA_RATE_BITS_PER_SECOND,
    G2U_COMM_RANGE,
    GD_BUFFER_CAPACITY_BITS,
)

class GroundUser:
    def __init__(
        self,
        user_id,
        position,
        buffer_capacity=GD_BUFFER_CAPACITY_BITS,
        data_rate=None,
        initial_data=None,
        bs=None,
    ):
        self.user_id = user_id
        self.position = position
        self.buffer_capacity = buffer_capacity
        self.current_buffer = initial_data if initial_data is not None else 0.0
        self.data_rate = (
            DEFAULT_GD_DATA_RATE_BITS_PER_SECOND if data_rate is None else float(data_rate)
        )
        self.comm_range = G2U_COMM_RANGE
        self.connected = None
        self.wait_time = 0
        self.last_served = -1
        self.bs = bs

    def generate_data(self, slot_duration):
        new_data = self.data_rate * slot_duration
        self.current_buffer = min(self.buffer_capacity, self.current_buffer + new_data)

    def update_wait_time(self, current_slot):
        if self.current_buffer > 0 and self.connected is None:
            self.wait_time += 1
        else:
            self.wait_time = 0
            self.last_served = current_slot

    def disconnect(self):
        self.connected = None
